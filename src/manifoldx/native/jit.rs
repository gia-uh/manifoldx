//! One native function per system/reaction. All addresses are constant offsets
//! into an invocation-private array. No host calls or embedded object pointers.
use crate::plan::{
    Expr, Frame,
    Kind::{self, *},
    Schema, Statement,
};
use anyhow::{Context, Result, bail, ensure};
use cranelift_codegen::ir::{
    AbiParam, InstBuilder, MemFlags, Value,
    condcodes::{FloatCC, IntCC},
    types::{F64, I64},
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext};
use cranelift_jit::JITModule;
use cranelift_module::Module;
use std::collections::{HashMap, HashSet};

enum Effect {
    Widget(std::sync::Arc<crate::ui::Widget>, Vec<Kind>),
    Consume(usize),
    Spawn(usize),
    Destroy(usize),
    Access(usize),
    Tone,
    DestroyOther,
    Bounce,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tone {
    pub hz: f64,
    pub seconds: f64,
}

#[derive(Default)]
pub struct Batch {
    pub bounced: bool,
    pub widgets: Vec<crate::ui::Item>,
    pub consumed: Vec<usize>,
    pub tones: Vec<Tone>,
    pub spawns: Vec<(usize, [u64; 3])>,
    pub destroyed: HashSet<usize>,
    pub writes: Vec<(usize, u64)>,
    pub events: Vec<(usize, Vec<u64>)>,
}

pub struct Input {
    pub dt: f64,
    pub held: Vec<u64>,
    pub pressed: Vec<u64>,
}

type Entry = unsafe extern "C" fn(*mut u64) -> u64;
pub struct Code {
    entry: Entry,
    words: usize,
    lanes: usize,
    keys: usize,
    payload: usize,
    outputs: Vec<(usize, usize, usize)>,
    effects: Vec<(usize, Effect)>,
}

impl Code {
    pub fn invoke(&self, state: &Frame, input: &Input, event: &[u64]) -> Result<Batch> {
        // State, dirty flags, dt, held, pressed, incoming event, then scratch
        // (locals and one presence flag + payload per potential emission).
        let n = self.lanes;
        let mut frame = vec![0; self.words];
        frame[..n].copy_from_slice(&state.lanes);
        frame[n * 2] = input.dt.to_bits();
        let k = n * 2 + 1;
        frame[k..k + self.keys].copy_from_slice(&input.held);
        frame[k + self.keys..k + self.keys * 2].copy_from_slice(&input.pressed);
        let start = k + self.keys * 2;
        frame[start..start + self.payload].copy_from_slice(event);
        // SAFETY: module outlives the scoped workers. Codegen checks every
        // offset against words. Only this call can access this allocation.
        let status = unsafe { (self.entry)(frame.as_mut_ptr()) };
        ensure!(status == 0, "expected lower <= upper");
        let mut batch = Batch::default();
        for (pos, effect) in &self.effects {
            if frame[*pos] == 0 {
                continue;
            }
            match *effect {
                Effect::Consume(key) => batch.consumed.push(key),
                Effect::Widget(ref widget, ref kinds) => {
                    let values = &frame[pos + 1..pos + 1 + kinds.len()];
                    batch.widgets.push(widget.item(kinds, values, state));
                }
                Effect::Bounce => batch.bounced = true,
                Effect::DestroyOther => {
                    batch.destroyed.insert(event[5] as usize);
                }
                Effect::Tone => {
                    let hz = f64::from_bits(frame[pos + 1]);
                    let seconds = f64::from_bits(frame[pos + 2]);
                    ensure!(
                        hz.is_finite() && hz > 0. && seconds.is_finite() && seconds > 0.,
                        "invalid tone"
                    );
                    batch.tones.push(Tone { hz, seconds });
                }
                Effect::Access(id) => {
                    ensure!(
                        state.live.binary_search_by_key(&id, |b| b.id).is_ok(),
                        "destroyed entity reference"
                    );
                }
                Effect::Spawn(kind) => batch
                    .spawns
                    .push((kind, std::array::from_fn(|i| frame[pos + 1 + i]))),
                Effect::Destroy(kind) => batch.destroyed.extend(
                    state
                        .live
                        .iter()
                        .filter(|b| b.kind == Some(kind))
                        .map(|b| b.id),
                ),
            }
        }
        Ok(Batch {
            writes: (0..n)
                .filter(|i| frame[n + i] != 0)
                .map(|i| (i, frame[i]))
                .collect(),
            events: self
                .outputs
                .iter()
                .filter(|(pos, _, _)| frame[*pos] != 0)
                .map(|&(pos, id, len)| (id, frame[pos + 1..pos + 1 + len].to_vec()))
                .collect(),
            ..batch
        })
    }
}

// Literal bounds can include signed constants and int-to-float promotions.
fn literal(e: &Expr) -> Option<f64> {
    match e.op.as_str() {
        "const" => e.value.as_f64(),
        "float" => literal(e.arg.as_deref()?),
        "neg" => Some(-literal(e.arg.as_deref()?)?),
        _ => None,
    }
}

struct Builder<'a, 'b> {
    ui: bool,
    b: FunctionBuilder<'a>,
    base: Value,
    schema: &'b Schema,
    event: Option<usize>,
    contact: Option<[usize; 2]>,
    words: usize,
    outputs: Vec<(usize, usize, usize)>,
    effects: Vec<(usize, Effect)>,
    locals: HashMap<usize, (usize, Kind)>,
    assigned: HashSet<usize>,
}

impl Builder<'_, '_> {
    fn offset(&self, i: usize) -> Result<i32> {
        ensure!(i < self.words, "frame offset out of range");
        Ok(i32::try_from(i.checked_mul(8).context("frame overflow")?)?)
    }
    fn load(&mut self, pos: usize, t: Kind) -> Result<Vec<Value>> {
        let ty = if t.lane() == Float { F64 } else { I64 };
        (0..t.width())
            .map(|i| {
                let offset = self.offset(pos + i)?;
                Ok(self.b.ins().load(ty, MemFlags::new(), self.base, offset))
            })
            .collect()
    }
    fn store(&mut self, pos: usize, values: &[Value]) -> Result<()> {
        for (i, &v) in values.iter().enumerate() {
            let offset = self.offset(pos + i)?;
            self.b.ins().store(MemFlags::new(), v, self.base, offset);
        }
        Ok(())
    }
    fn flag(&mut self, pos: usize) -> Result<()> {
        let one = self.b.ins().iconst(I64, 1);
        self.store(pos, &[one])
    }
    fn effect(&mut self, effect: Effect, width: usize) -> Result<usize> {
        let pos = self.words;
        self.words += 1 + width;
        self.effects.push((pos, effect));
        self.flag(pos)?;
        Ok(pos + 1)
    }
    fn typed(&mut self, e: &Expr, t: Kind) -> Result<Vec<Value>> {
        ensure!(e.r#type == t, "expected {t:?}");
        self.expr(e)
    }
    fn expr(&mut self, e: &Expr) -> Result<Vec<Value>> {
        let op = e.op.as_str();
        let t = e.r#type;
        let dt = self.schema.state.lanes.len() * 2;
        let keys = self.schema.keys;
        match op {
            "widget" | "activated" if self.ui && t == Bool => {
                let id = e.id.context("missing control id")?;
                ensure!(id > 0, "invalid control id");
                if op == "widget" {
                    let spec = crate::ui::Widget::new(id, e, self.schema)?;
                    if let Some(slot) = spec.binding {
                        self.effect(Effect::Access(self.schema.state.owners[slot]), 0)?;
                    }
                    let mut values = vec![];
                    for field in &e.args {
                        ensure!(field.r#type != Vec3, "expected scalar label field");
                        values.push(self.expr(field)?[0]);
                    }
                    let kinds = e.args.iter().map(|a| a.r#type).collect();
                    let pos = self.effect(Effect::Widget(spec.into(), kinds), values.len())?;
                    self.store(pos, &values)?;
                }
                let active = self.load(dt + 1 + 2 * keys, Int)?[0];
                let hit = self.b.ins().icmp_imm(IntCC::Equal, active, id as i64);
                Ok(vec![self.b.ins().uextend(I64, hit)])
            }
            "const" => {
                let bits = t.bits(&e.value)?;
                Ok(vec![if t == Float {
                    self.b.ins().f64const(f64::from_bits(bits))
                } else {
                    self.b.ins().iconst(I64, bits as i64)
                }])
            }
            "load" => {
                let pos = e.slot.context("missing slot")?;
                self.schema.state.check(pos, t)?;
                self.effect(Effect::Access(self.schema.state.owners[pos]), 0)?;
                self.load(pos, t)
            }
            "choose" => {
                let test = self.typed(e.arg.as_deref().context("missing test")?, Bool)?[0];
                let yes = self.b.create_block();
                let no = self.b.create_block();
                let join = self.b.create_block();
                let pos = self.words;
                self.words += t.width();
                self.b.ins().brif(test, yes, &[], no, &[]);
                for (block, arm) in [(yes, &e.left), (no, &e.right)] {
                    self.b.switch_to_block(block);
                    let value = self.typed(arm.as_deref().context("missing branch")?, t)?;
                    self.store(pos, &value)?;
                    self.b.ins().jump(join, &[]);
                }
                self.b.switch_to_block(join);
                self.load(pos, t)
            }
            "local" => {
                let id = e.id.context("missing local")?;
                ensure!(self.assigned.contains(&id), "unassigned local");
                let (pos, kind) = self.locals[&id];
                ensure!(kind == t, "wrong local type");
                self.load(pos, t)
            }
            "normal" if t == Vec3 && self.contact.is_some() => self.load(dt + 1 + 2 * keys, Vec3),
            "event" => {
                let layout = &self.schema.events[self.event.context("no incoming event")?];
                let &(pos, kind) = layout
                    .fields
                    .get(e.field.context("missing field")?)
                    .context("invalid field")?;
                ensure!(kind == t, "wrong event field type");
                self.load(dt + 1 + 2 * keys + pos, t)
            }
            "dt" if t == Float => self.load(dt, t),
            "held" | "pressed" if t == Bool => {
                let key = e.key.context("missing key")?;
                ensure!(key < keys, "invalid key");
                if self.ui {
                    self.effect(Effect::Consume(key), 0)?;
                }
                self.load(dt + 1 + if op == "pressed" { keys } else { 0 } + key, t)
            }
            "vec3" | "clamp" => {
                ensure!(e.args.len() == 3, "expected three arguments");
                let mut args = vec![];
                for a in &e.args {
                    args.push(self.typed(a, Float)?[0]);
                }
                if op == "vec3" && t == Vec3 {
                    return Ok(args);
                }
                ensure!(op == "clamp" && t == Float, "wrong result type");
                if let (Some(lo), Some(hi)) = (literal(&e.args[1]), literal(&e.args[2])) {
                    ensure!(lo <= hi, "expected lower <= upper");
                } else {
                    // Ordered comparison rejects NaNs too. Fail before publishing
                    // any writes or events from this private invocation frame.
                    let valid = self
                        .b
                        .ins()
                        .fcmp(FloatCC::LessThanOrEqual, args[1], args[2]);
                    let resume = self.b.create_block();
                    let fail = self.b.create_block();
                    self.b.ins().brif(valid, resume, &[], fail, &[]);
                    self.b.switch_to_block(fail);
                    let status = self.b.ins().iconst(I64, 1);
                    self.b.ins().return_(&[status]);
                    self.b.switch_to_block(resume);
                }
                let lower = self.b.ins().fmax(args[0], args[1]);
                Ok(vec![self.b.ins().fmin(lower, args[2])])
            }
            "lane" | "float" | "not" | "neg" | "abs" => {
                let a = e.arg.as_deref().context("missing operand")?;
                let v = self.expr(a)?;
                let x = v[0];
                Ok(vec![match (op, a.r#type, t) {
                    ("lane", Vec3, Float) => *v
                        .get(e.index.context("missing index")?)
                        .context("invalid lane")?,
                    ("float", Int | Bool, Float) => self.b.ins().fcvt_from_sint(F64, x),
                    ("not", Bool, Bool) => self.b.ins().bxor_imm(x, 1),
                    ("neg", Int, Int) => self.b.ins().ineg(x),
                    ("neg", Float, Float) => self.b.ins().fneg(x),
                    ("abs", Int, Int) => self.b.ins().iabs(x),
                    ("abs", Float, Float) => self.b.ins().fabs(x),
                    _ => bail!("invalid unary operation"),
                }])
            }
            _ => {
                let a = e.left.as_deref().context("missing left operand")?;
                let b = e.right.as_deref().context("missing right operand")?;
                if matches!(op, "and" | "or") {
                    ensure!(t == Bool, "expected boolean result");
                    let left = self.typed(a, Bool)?[0];
                    let rhs = self.b.create_block();
                    let join = self.b.create_block();
                    let result = self.b.append_block_param(join, I64);
                    if op == "and" {
                        self.b.ins().brif(left, rhs, &[], join, &[left.into()]);
                    } else {
                        self.b.ins().brif(left, join, &[left.into()], rhs, &[]);
                    }
                    // Compile and validate the RHS even when execution skips it.
                    self.b.switch_to_block(rhs);
                    let right = self.typed(b, Bool)?[0];
                    self.b.ins().jump(join, &[right.into()]);
                    self.b.switch_to_block(join);
                    return Ok(vec![result]);
                }
                let x = self.expr(a)?;
                let y = self.expr(b)?;
                if a.r#type == Vec3 && t == Vec3 {
                    return match (op, b.r#type) {
                        ("add", Vec3) => Ok(x
                            .iter()
                            .zip(y)
                            .map(|(&l, r)| self.b.ins().fadd(l, r))
                            .collect()),
                        ("mul", Float) => {
                            Ok(x.iter().map(|&l| self.b.ins().fmul(l, y[0])).collect())
                        }
                        _ => bail!("unsupported vector operation"),
                    };
                }
                ensure!(a.r#type == b.r#type, "mismatched binary operands");
                Ok(vec![self.binary(op, a.r#type, t, x[0], y[0])?])
            }
        }
    }
    fn binary(
        &mut self,
        op: &str,
        operand: Kind,
        result: Kind,
        x: Value,
        y: Value,
    ) -> Result<Value> {
        Ok(match (op, operand, result) {
            ("max", Int, Int) => self.b.ins().smax(x, y),
            ("max", Float, Float) => {
                let larger = self.b.ins().fcmp(FloatCC::GreaterThan, y, x);
                self.b.ins().select(larger, y, x)
            }
            ("add", Int, Int) => self.b.ins().iadd(x, y),
            ("sub", Int, Int) => self.b.ins().isub(x, y),
            ("mul", Int, Int) => self.b.ins().imul(x, y),
            ("add", Float, Float) => self.b.ins().fadd(x, y),
            ("sub", Float, Float) => self.b.ins().fsub(x, y),
            ("mul", Float, Float) => self.b.ins().fmul(x, y),
            ("div", Float, Float) => self.b.ins().fdiv(x, y),
            (_, Int | Float | Bool, Bool) => {
                let (i, f) = match op {
                    "eq" => (IntCC::Equal, FloatCC::Equal),
                    "ne" => (IntCC::NotEqual, FloatCC::NotEqual),
                    "lt" if operand != Bool => (IntCC::SignedLessThan, FloatCC::LessThan),
                    "le" if operand != Bool => {
                        (IntCC::SignedLessThanOrEqual, FloatCC::LessThanOrEqual)
                    }
                    "gt" if operand != Bool => (IntCC::SignedGreaterThan, FloatCC::GreaterThan),
                    "ge" if operand != Bool => {
                        (IntCC::SignedGreaterThanOrEqual, FloatCC::GreaterThanOrEqual)
                    }
                    _ => bail!("unsupported comparison {op}"),
                };
                let flag = if operand == Float {
                    self.b.ins().fcmp(f, x, y)
                } else {
                    self.b.ins().icmp(i, x, y)
                };
                self.b.ins().uextend(I64, flag)
            }
            _ => bail!("unsupported binary operation {op}"),
        })
    }
    // Keep every address constant, including for a type with several
    // instances. Only the matching ID writes to its private state lanes.
    fn bounce(&mut self) -> Result<()> {
        let [kind, _] = self.contact.context("bounce requires a contact")?;
        ensure!(
            !self.schema.templates.contains_key(&kind),
            "bounce requires a setup entity"
        );
        let lanes = self.schema.state.lanes.len();
        let payload = 2 * lanes + 1 + 2 * self.schema.keys;
        let normal = self.load(payload, Vec3)?;
        let face = self.load(payload + 3, Float)?;
        let first = self.load(payload + 4, Int)?[0];
        let zero = self.b.ins().f64const(0.);
        for body in self
            .schema
            .initial
            .iter()
            .filter(|b| b.kind == Some(kind) && b.collider.is_some())
        {
            let position = body.position.context("bounce requires a transform")?;
            let velocity = body.velocity.context("bounce requires a velocity")?;
            let matches = self.b.ins().icmp_imm(IntCC::Equal, first, body.id as i64);
            for (i, &n) in normal.iter().enumerate() {
                let active = self.b.ins().fcmp(FloatCC::NotEqual, n, zero);
                let selected = self.b.ins().band(matches, active);
                let update = self.b.create_block();
                let next = self.b.create_block();
                self.b.ins().brif(selected, update, &[], next, &[]);
                self.b.switch_to_block(update);
                self.store(position + i, &face)?;
                self.flag(lanes + position + i)?;
                let v = self.load(velocity + i, Float)?[0];
                let speed = self.b.ins().fmul(v, n);
                let incoming = self.b.ins().fcmp(FloatCC::LessThan, speed, zero);
                let reflected = self.b.ins().fneg(v);
                let result = self.b.ins().select(incoming, reflected, v);
                self.store(velocity + i, &[result])?;
                self.flag(lanes + velocity + i)?;
                self.b.ins().jump(next, &[]);
                self.b.switch_to_block(next);
            }
        }
        Ok(())
    }

    // True if every path returned. Only definitely assigned locals survive a join.
    fn block(&mut self, body: &[Statement]) -> Result<bool> {
        for (i, s) in body.iter().enumerate() {
            let exits = match s {
                Statement::Widget { value } => {
                    ensure!(self.ui && value.op == "widget", "expected UI widget");
                    self.typed(value, Bool)?;
                    false
                }
                Statement::Let { id, value } => {
                    let v = self.expr(value)?;
                    let (pos, t) = *self.locals.entry(*id).or_insert_with(|| {
                        let pos = self.words;
                        self.words += v.len();
                        (pos, value.r#type)
                    });
                    ensure!(t == value.r#type, "local type changed");
                    self.assigned.insert(*id);
                    self.store(pos, &v)?;
                    false
                }
                Statement::Store { slot, value } => {
                    self.schema.state.check(*slot, value.r#type)?;
                    self.effect(Effect::Access(self.schema.state.owners[*slot]), 0)?;
                    let v = self.expr(value)?;
                    self.store(*slot, &v)?;
                    for j in 0..v.len() {
                        self.flag(self.schema.state.lanes.len() + slot + j)?;
                    }
                    false
                }
                Statement::Spawn { kind, position } => {
                    ensure!(
                        self.schema.templates.contains_key(kind),
                        "unknown spawn template"
                    );
                    let value = self.typed(position, Vec3)?;
                    let pos = self.effect(Effect::Spawn(*kind), 3)?;
                    self.store(pos, &value)?;
                    false
                }
                Statement::Destroy { kind } => {
                    ensure!(*kind < self.schema.type_count, "unknown query type");
                    self.effect(Effect::Destroy(*kind), 0)?;
                    false
                }
                Statement::Bounce => {
                    self.bounce()?;
                    self.effect(Effect::Bounce, 0)?;
                    false
                }
                Statement::DestroyOther => {
                    ensure!(self.contact.is_some(), "destroy other requires a contact");
                    self.effect(Effect::DestroyOther, 0)?;
                    false
                }
                Statement::Tone { hz, seconds } => {
                    let hz = self.typed(hz, Float)?[0];
                    let seconds = self.typed(seconds, Float)?[0];
                    let pos = self.effect(Effect::Tone, 2)?;
                    self.store(pos, &[hz, seconds])?;
                    false
                }
                Statement::Emit { event, args } => {
                    let layout = self.schema.events.get(*event).context("invalid emission")?;
                    ensure!(layout.fields.len() == args.len(), "wrong event arity");
                    let pos = self.words;
                    let len = layout.lanes.len();
                    self.outputs.push((pos, *event, len));
                    self.words += 1 + len;
                    self.flag(pos)?;
                    for (&(offset, t), arg) in layout.fields.iter().zip(args) {
                        let values = self.typed(arg, t)?;
                        self.store(pos + 1 + offset, &values)?;
                    }
                    false
                }
                Statement::Return => {
                    let ok = self.b.ins().iconst(I64, 0);
                    self.b.ins().return_(&[ok]);
                    true
                }
                Statement::If {
                    test,
                    then,
                    otherwise,
                } => {
                    let value = self.typed(test, Bool)?[0];
                    let yes = self.b.create_block();
                    let no = self.b.create_block();
                    let next = self.b.create_block();
                    self.b.ins().brif(value, yes, &[], no, &[]);
                    let before = self.assigned.clone();
                    self.b.switch_to_block(yes);
                    let left_exit = self.block(then)?;
                    if !left_exit {
                        self.b.ins().jump(next, &[]);
                    }
                    let left = std::mem::replace(&mut self.assigned, before);
                    self.b.switch_to_block(no);
                    let right_exit = self.block(otherwise)?;
                    if !right_exit {
                        self.b.ins().jump(next, &[]);
                    }
                    if right_exit {
                        self.assigned = left;
                    } else if !left_exit {
                        self.assigned.retain(|id| left.contains(id));
                    }
                    if !(left_exit && right_exit) {
                        self.b.switch_to_block(next);
                    }
                    left_exit && right_exit
                }
            };
            if exits {
                ensure!(i + 1 == body.len(), "unreachable statement after return");
                return Ok(true);
            }
        }
        Ok(false)
    }
}

fn compile(
    module: &mut JITModule,
    schema: &Schema,
    event: Option<usize>,
    contact: Option<[usize; 2]>,
    ui: bool,
    body: &[Statement],
) -> Result<Code> {
    let mut ctx = module.make_context();
    let pointer = module.target_config().pointer_type();
    ctx.func.signature.params.push(AbiParam::new(pointer));
    ctx.func.signature.returns.push(AbiParam::new(I64));
    let id = module.declare_anonymous_function(&ctx.func.signature)?;
    let mut context = FunctionBuilderContext::new();
    let mut b = FunctionBuilder::new(&mut ctx.func, &mut context);
    let entry = b.create_block();
    b.append_block_params_for_function_params(entry);
    b.switch_to_block(entry);
    let base = b.block_params(entry)[0];
    let lanes = schema.state.lanes.len();
    let keys = schema.keys;
    let payload = event.map_or(
        if contact.is_some() {
            6
        } else {
            usize::from(ui)
        },
        |i| schema.events[i].lanes.len(),
    );
    let mut gen_fn = Builder {
        ui,
        b,
        base,
        schema,
        event,
        contact,
        words: 2 * lanes + 1 + 2 * keys + payload,
        outputs: vec![],
        effects: vec![],
        locals: HashMap::new(),
        assigned: HashSet::new(),
    };
    if !gen_fn.block(body)? {
        let ok = gen_fn.b.ins().iconst(I64, 0);
        gen_fn.b.ins().return_(&[ok]);
    }
    gen_fn.b.seal_all_blocks();
    let Builder {
        b,
        words,
        outputs,
        effects,
        ..
    } = gen_fn;
    b.finalize();
    module.define_function(id, &mut ctx)?;
    module.finalize_definitions()?;
    // SAFETY: the module's native calling convention, one pointer argument,
    // u64 status result. No pointer is published before successful finalization.
    let entry =
        unsafe { std::mem::transmute::<*const u8, Entry>(module.get_finalized_function(id)) };
    Ok(Code {
        entry,
        lanes,
        keys,
        payload,
        words,
        outputs,
        effects,
    })
}

// Compile and run on one owner thread. The scheduler's scoped pool has joined
// before the module is released, including when a command fails.
pub fn execute<T>(
    plan: &crate::plan::Plan,
    schema: &Schema,
    state: Frame,
    ports: crate::scheduler::Ports,
    run: impl FnOnce(&mut crate::scheduler::Scheduler) -> Result<T>,
) -> Result<T> {
    use cranelift_jit::JITBuilder;
    use cranelift_module::default_libcall_names;
    let mut module = JITModule::new(JITBuilder::new(default_libcall_names())?);
    let result = (|| {
        let systems = plan
            .systems
            .iter()
            .map(|s| compile(&mut module, schema, None, None, false, &s.body))
            .collect::<Result<Vec<_>>>()?;
        let reactions = plan
            .reactions
            .iter()
            .map(|r| compile(&mut module, schema, r.event, r.contact, false, &r.body))
            .collect::<Result<Vec<_>>>()?;
        let interface = plan
            .ui
            .as_ref()
            .map(|u| {
                ensure!(!u.resolution.contains(&0), "invalid UI resolution");
                compile(&mut module, schema, None, None, true, &u.body)
            })
            .transpose()?;
        crate::scheduler::with_workers(plan, schema, &systems, &reactions, state, ports, |s| {
            s.install_ui(interface)?;
            run(s)
        })
    })();
    // SAFETY: all Code instances are private to the closure above and gone.
    unsafe { module.free_memory() };
    result
}
