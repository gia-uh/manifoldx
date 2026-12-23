@group(0) @binding(0) var<uniform> camera: mat4x4<f32>;

struct Vertex {
    @builtin(position) clip: vec4f,
    @location(0) normal: vec3f,
    @location(1) color: vec3f,
}

@vertex
fn vertex(@location(0) point: vec3f, @location(1) normal: vec3f,
          @location(2) scale: vec3f, @location(3) offset: vec3f,
          @location(4) color: vec3f) -> Vertex {
    return Vertex(camera * vec4f(point * scale + offset, 1.0), normal, color);
}

override srgb_surface: bool = true;

@fragment
fn fragment(v: Vertex) -> @location(0) vec4f {
    let light = normalize(vec3f(-0.3, 0.6, 1.0));
    let diffuse = clamp(dot(normalize(v.normal), light) * 1.25, 0.0, 1.0);
    let rgb = v.color * (0.62 + 0.38 * diffuse);
    if !srgb_surface {
        return vec4f(rgb, 1.0);
    }
    // Mesh colors are sRGB. Undo the transfer before hardware encoding.
    let linear = select(pow((rgb + 0.055) / 1.055, vec3f(2.4)),
                        rgb / 12.92, rgb <= vec3f(0.04045));
    return vec4f(linear, 1.0);
}
