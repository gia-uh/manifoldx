//! Structured CPU instructions for live component collection systems.
use crate::ecs::{EntityId, Selection, World};

pub type Word = (String, usize, usize, usize, usize, f32);

#[derive(Clone, Copy)]
enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Pow,
}

#[derive(Clone, Copy)]
enum Instruction {
    For {
        query: usize,
        row: usize,
        end: usize,
    },
    Read {
        row: usize,
        column: usize,
        offset: usize,
        width: usize,
    },
    Store {
        row: usize,
        column: usize,
        offset: usize,
        width: usize,
    },
    Constant(f32),
    Time,
    Dt,
    Save(usize),
    Load(usize),
    Lane(usize),
    Unary(fn(f32) -> f32),
    Binary(Binary),
}

pub struct Program {
    queries: Vec<Selection>,
    code: Vec<Instruction>,
    requirements: Vec<(usize, usize, String)>,
}

impl Program {
    pub fn decode(
        queries: Vec<Selection>,
        words: Vec<Word>,
        requirements: Vec<(usize, usize, String)>,
    ) -> Result<Self, &'static str> {
        if queries.len() > 32 || words.len() > 512 || requirements.len() > 512 {
            return Err("selection system exceeds program limits");
        }
        let len = words.len();
        let code = words
            .into_iter()
            .enumerate()
            .map(|(pc, (op, a, b, c, d, value))| {
                Ok(match op.as_str() {
                    "for" if a < queries.len() && b < 16 && pc < c && c <= len => {
                        Instruction::For {
                            query: a,
                            row: b,
                            end: c,
                        }
                    }
                    "read" if a < 16 && b < 4096 && c < 256 && (1..=4).contains(&d) => {
                        Instruction::Read {
                            row: a,
                            column: b,
                            offset: c,
                            width: d,
                        }
                    }
                    "store" if a < 16 && b < 4096 && c < 256 && (1..=4).contains(&d) => {
                        Instruction::Store {
                            row: a,
                            column: b,
                            offset: c,
                            width: d,
                        }
                    }
                    "constant" if value.is_finite() => Instruction::Constant(value),
                    "time" => Instruction::Time,
                    "dt" => Instruction::Dt,
                    "save" if a < 512 => Instruction::Save(a),
                    "load" if a < 512 => Instruction::Load(a),
                    "lane" if a < 4 => Instruction::Lane(a),
                    "neg" => Instruction::Unary(|x| -x),
                    "sqrt" => Instruction::Unary(f32::sqrt),
                    "sin" => Instruction::Unary(f32::sin),
                    "cos" => Instruction::Unary(f32::cos),
                    "add" => Instruction::Binary(Binary::Add),
                    "sub" => Instruction::Binary(Binary::Sub),
                    "mul" => Instruction::Binary(Binary::Mul),
                    "div" => Instruction::Binary(Binary::Div),
                    "pow" => Instruction::Binary(Binary::Pow),
                    _ => return Err("invalid selection instruction"),
                })
            })
            .collect::<Result<_, _>>()?;
        if requirements
            .iter()
            .any(|(query, _, _)| *query >= queries.len())
        {
            return Err("invalid selection owner requirement");
        }
        Ok(Self {
            queries,
            code,
            requirements,
        })
    }

    fn membership(&self, world: &World) -> Result<Vec<Vec<EntityId>>, String> {
        let members = self
            .queries
            .iter()
            .map(|query| world.select(query))
            .collect::<Result<Vec<_>, _>>()?;
        for (query, column, message) in &self.requirements {
            if *column == self.queries[*query].component {
                continue;
            }
            for &id in &members[*query] {
                if !world
                    .is_member(*column, id)
                    .map_err(|err| err.to_string())?
                {
                    return Err(message.clone());
                }
            }
        }
        Ok(members)
    }

    pub fn validate(&self, world: &World) -> Result<(), String> {
        self.membership(world).map(|_| ())
    }

    pub fn dispatch(&self, world: &mut World, dt: f32, time: f32) -> Result<usize, String> {
        let members = self.membership(world)?;
        let rows = members.first().map_or(0, Vec::len);
        Step {
            code: &self.code,
            members: &members,
            stack: Vec::with_capacity(16),
            locals: [None; 512],
            rows: [None; 16],
            dt,
            time,
        }
        .run(world, 0, self.code.len(), 0)?;
        Ok(rows)
    }
}

#[derive(Clone, Copy)]
struct Value {
    lanes: [f32; 4],
    width: usize,
}

impl Value {
    fn scalar(value: f32) -> Self {
        Self {
            lanes: [value; 4],
            width: 1,
        }
    }
}

struct Step<'a> {
    code: &'a [Instruction],
    members: &'a [Vec<EntityId>],
    stack: Vec<Value>,
    locals: [Option<Value>; 512],
    rows: [Option<EntityId>; 16],
    dt: f32,
    time: f32,
}

impl Step<'_> {
    fn pop(&mut self) -> Result<Value, &'static str> {
        self.stack.pop().ok_or("selection operand stack underflow")
    }

    fn run(
        &mut self,
        world: &mut World,
        mut pc: usize,
        end: usize,
        depth: usize,
    ) -> Result<(), &'static str> {
        while pc < end {
            let value = match self.code[pc] {
                Instruction::For {
                    query,
                    row,
                    end: next,
                } => {
                    if depth == 16 || next > end || self.rows[row].is_some() {
                        return Err("invalid selection loop nesting");
                    }
                    for &id in &self.members[query] {
                        self.rows[row] = Some(id);
                        self.run(world, pc + 1, next, depth + 1)?;
                    }
                    self.rows[row] = None;
                    pc = next;
                    continue;
                }
                Instruction::Read {
                    row,
                    column,
                    offset,
                    width,
                } => {
                    let id = self.rows[row].ok_or("selection row is out of scope")?;
                    let field = world.selection_field(id, column, offset, width)?;
                    let mut value = Value::scalar(field[0]);
                    value.width = width;
                    value.lanes[..width].copy_from_slice(field);
                    Some(value)
                }
                Instruction::Store {
                    row,
                    column,
                    offset,
                    width,
                } => {
                    let id = self.rows[row].ok_or("selection row is out of scope")?;
                    let value = self.pop()?;
                    if value.width != width {
                        return Err("selection store width mismatch");
                    }
                    world.write_selection_field(id, column, offset, &value.lanes[..width])?;
                    None
                }
                Instruction::Constant(value) => Some(Value::scalar(value)),
                Instruction::Time => Some(Value::scalar(self.time)),
                Instruction::Dt => Some(Value::scalar(self.dt)),
                Instruction::Save(slot) => {
                    self.locals[slot] = Some(self.pop()?);
                    None
                }
                Instruction::Load(slot) => {
                    Some(self.locals[slot].ok_or("selection local is uninitialized")?)
                }
                Instruction::Lane(lane) => {
                    let value = self.pop()?;
                    if lane >= value.width {
                        return Err("selection coordinate is outside the vector");
                    }
                    Some(Value::scalar(value.lanes[lane]))
                }
                Instruction::Unary(op) => {
                    let mut value = self.pop()?;
                    value.lanes = value.lanes.map(op);
                    Some(value)
                }
                Instruction::Binary(op) => {
                    let right = self.pop()?;
                    let mut left = self.pop()?;
                    if left.width != right.width && left.width.min(right.width) != 1 {
                        return Err("selection operands have incompatible widths");
                    }
                    let left_scalar = (left.width == 1).then_some(left.lanes[0]);
                    let right_scalar = (right.width == 1).then_some(right.lanes[0]);
                    left.width = left.width.max(right.width);
                    for i in 0..left.width {
                        let a = left_scalar.unwrap_or(left.lanes[i]);
                        let b = right_scalar.unwrap_or(right.lanes[i]);
                        left.lanes[i] = match op {
                            Binary::Add => a + b,
                            Binary::Sub => a - b,
                            Binary::Mul => a * b,
                            Binary::Div => a / b,
                            Binary::Pow => a.powf(b),
                        };
                    }
                    Some(left)
                }
            };
            if let Some(value) = value {
                if self.stack.len() == 512 {
                    return Err("selection operand stack overflow");
                }
                self.stack.push(value);
            }
            pc += 1;
        }
        if !self.stack.is_empty() {
            return Err("unbalanced selection operand stack");
        }
        Ok(())
    }
}
