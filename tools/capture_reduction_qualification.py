"""Emit an additive coverage patch; never regenerate immutable old records.

Run with PYTHONPATH=.:build:tests/python. Review/apply the emitted patch after
all cases succeed. This is current runtime qualification, not manifest promotion.
"""
import json
import subprocess
from pathlib import Path

import vulkan_conformance as vc


def main():
    path = Path('docs/vulkan_coverage.json')
    text = path.read_text()
    old = json.loads(subprocess.check_output([
        'git', 'show', '87e4bb5fb2d8b0d9c3831248f2ff35b1baee418c:docs/vulkan_coverage.json']))
    current = json.loads(text)
    assert all(current[k] == old[k] for k in old)
    with vc.coverage_recording():
        for case in vc.REDUCTION_QUALIFICATION_CASES:
            vc.run_reduction_qualification_case(case)
        captured = vc.coverage_snapshot()
    assert set(captured).isdisjoint(old)
    # Existing new captures are immutable too; a new run is not a refresh.
    assert all(current[k] == v for k, v in captured.items() if k in current)
    additions = {k: v for k, v in captured.items() if k not in current}
    if not additions:
        print('No missing qualification records.')
        return
    assert text.endswith('\n  }\n}\n')
    lines = ['  ' + json.dumps(k) + ':' + json.dumps(v, separators=(',', ':'), sort_keys=True)
             for k, v in sorted(additions.items())]
    print('*** Begin Patch\n*** Update File: docs/vulkan_coverage.json\n@@')
    print('     "schema": "aten::nll_loss_forward.output"\n-  }\n+  },')
    print('\n'.join('+' + line + (',' if i + 1 < len(lines) else '')
                    for i, line in enumerate(lines)))
    print(' }\n*** End Patch')


if __name__ == '__main__':
    main()
