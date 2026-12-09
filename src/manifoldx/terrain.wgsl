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

// Surface 14 uses the ninth array layer (two independent slope fields in RG and BA).
// The vertex column carries flow XZ, horizontal distance from the bank, and sea fraction.
fn shore_water(tex: texture_2d_array<f32>, smp: sampler, bed: vec3<f32>, water: vec4<f32>,
               p: vec2<f32>, footprint: f32, view: vec3<f32>, time: f32, sunlight: vec3<f32>) -> vec3<f32> {
    let coast = clamp(water.w, 0.0, 1.0);
    let offshore = max(water.z, 0.0);
    // An interpolated current may approach zero between opposite bank tangents.
    // Preserve its magnitude there so the wave phase remains continuous.
    let flow = water.xy / max(length(water.xy), 1.0);
    // Crossfade two advected phases. Each resets only when its contribution is zero;
    // eight seconds divides the animation clock period exactly for every flow direction.
    let scroll = fract(time * 0.125);
    let next = fract(scroll + 0.5);
    let phase = p * 0.25;
    let lod = max(0.0, log2(max(footprint * f32(textureDimensions(tex).x), 1.0)));
    let a = textureSampleLevel(tex, smp, fract(phase - flow * scroll * 0.44), 8, lod).rg * 2.0 - 1.0;
    let b = textureSampleLevel(tex, smp, fract(p.yx * 0.125 - flow.yx * next * 0.30), 8, max(lod - 1.0, 0.0)).ba * 2.0 - 1.0;
    let wave = mix(b.yx, a, 1.0 - abs(2.0 * scroll - 1.0));
    let slope = wave * mix(0.12, 0.25, coast);
    let normal = normalize(vec3<f32>(slope.x, 1.0, slope.y));
    let v = normalize(view);
    let fresnel = 0.035 + 0.78 * pow(1.0 - clamp(dot(normal, v), 0.0, 1.0), 5.0);
    let reflection = reflect(-v, normal);
    let sky = mix(vec3<f32>(0.31, 0.51, 0.63), vec3<f32>(0.13, 0.34, 0.54), clamp(reflection.y, 0.0, 1.0));
    let depth = smoothstep(0.0, mix(3.2, 22.0, coast), offshore);
    let deep = mix(vec3<f32>(0.023, 0.075, 0.062), vec3<f32>(0.018, 0.115, 0.15), coast);
    var color = mix(mix(bed, deep, depth), sky, fresnel);
    let half_vector = normalize(v + sunlight);
    color += vec3<f32>(0.95, 0.87, 0.68) * 0.40 * pow(max(dot(normal, half_vector), 0.0), 120.0);
    // The thin swash retreats between crests. River banks keep their sediment colour.
    let swash = 0.30 + 0.95 * wave.x + 0.25 * sin(offshore * 1.8 - time * 0.78539816);
    let foam = coast * (1.0 - smoothstep(0.12, 1.4, offshore)) * smoothstep(0.12, 0.67, swash);
    return mix(color, vec3<f32>(0.66, 0.74, 0.73), foam * 0.72);
}
