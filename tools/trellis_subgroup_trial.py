"""Generate RX 9070 XT shader trials from the optimized sibling fork, without editing it."""
from pathlib import Path

root = Path(__file__).resolve().parents[1]
src = root.parent / 'llama.cpp/ggml/src/ggml-vulkan/vulkan-shaders/trellis2_id.comp'
dest = root / 'build/subgroup-tune'
dest.mkdir(parents=True, exist_ok=True)
original = src.read_text()
assert original.count('    sums[lane] = sum;') == 1
for label, extension, reduction in (
    ('shuffle', 'shuffle', '''        for (uint stride = 32; stride > 0; stride >>= 1) {
            sum += subgroupShuffleXor(sum, stride);
        }'''),
    ('add', 'arithmetic', '        sum = subgroupAdd(sum);'),
):
    preamble = '#version 450\n#extension GL_KHR_shader_subgroup_basic : require\n'
    preamble += f'#extension GL_KHR_shader_subgroup_{extension} : require'
    trial = original.replace('#version 450', preamble)
    trial = trial.replace('    sums[lane] = sum;', '''    if (gl_SubgroupSize == 64 && gl_NumSubgroups == 1) {
''' + reduction + '''
        if (gl_SubgroupInvocationID == 0) y[out_id] = sum;
        return;
    }
    sums[lane] = sum;''')
    (dest / f'{label}.comp').write_text(trial)
