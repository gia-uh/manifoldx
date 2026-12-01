// Surface 13 uses four interpolated material weights in the auxiliary vertex column.
// Layers 0..3 modulate the mesh colour (linear 0.42 is neutral). Layers 4..7 store
// tangent normals, sRGB-encoded from [0,1], and linear roughness in alpha.
struct TerrainSample {
    color: vec3<f32>,
    normal: vec3<f32>,
    roughness: f32,
}
fn terrain_sample(tex: texture_2d_array<f32>, smp: sampler, base: vec3<f32>, normal: vec3<f32>,
                  rough: f32, weights: vec4<f32>, pos: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>,
                  distance_to_eye: f32) -> TerrainSample {
    var result = TerrainSample(base, normal, rough);
    let strength = 1.0 - smoothstep(48.0, 144.0, distance_to_eye);
    if strength <= 0.0 || dot(weights, vec4<f32>(1.0)) < 0.001 || textureNumLayers(tex) < 8u { return result; }
    // Mirror-repeat with the existing clamped baked sampler. Four metres divides the
    // floating-origin period (256 m), so both phase and orientation survive rebases.
    let uv = pos * 0.25;
    let direction = select(vec2<f32>(1.0), vec2<f32>(-1.0), fract(uv * 0.5) >= vec2<f32>(0.5));
    let coord = 1.0 - abs(fract(uv * 0.5) * 2.0 - 1.0);
    // A conservative footprint handles grazing angles in a single trilinear lookup.
    let footprint = max(dot(dx, dx), dot(dy, dy)) * f32(textureDimensions(tex).x) * f32(textureDimensions(tex).x);
    let lod = max(0.0, 0.5 * log2(max(footprint, 1.0)));
    let relief_strength = 1.0 - smoothstep(12.0, 28.0, distance_to_eye);
    var slope = vec2<f32>(0.0);
    for (var layer = 0; layer < 4; layer++) {
        let w = weights[layer] * strength;
        if w > 0.001 {
            let paint = textureSampleLevel(tex, smp, coord, layer, lod).rgb;
            result.color += w * (paint * base / 0.42 - base);
            if relief_strength > 0.0 {
                let relief = textureSampleLevel(tex, smp, coord, layer + 4, lod);
                slope += w * relief_strength * (relief.xy * 2.0 - 1.0) * direction;
                result.roughness += w * relief_strength * (relief.a - rough);
            }
        }
    }
    result.normal = normalize(normal + vec3<f32>(slope.x, 0.0, -slope.y) * 0.65);
    return result;
}
