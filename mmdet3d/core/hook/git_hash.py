import os
import subprocess
from mmcv.runner import HOOKS, Hook


@HOOKS.register_module()
class GitHashHook(Hook):
    """Write git commit hash and diff to work_dir at training start."""

    def __init__(self):
        super().__init__()

    def before_run(self, runner):
        work_dir = runner.work_dir
        try:
            hash_ = subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=work_dir).decode().strip()
            diff_ = subprocess.check_output(
                ['git', 'diff', '--stat'], cwd=work_dir).decode().strip()
            with open(os.path.join(work_dir, 'git_hash.txt'), 'w') as f:
                f.write(hash_ + '\n')
                if diff_:
                    f.write('\nUncommitted changes:\n' + diff_ + '\n')
        except Exception:
            pass
