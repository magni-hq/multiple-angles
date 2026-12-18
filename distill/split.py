"""Train / held-out split of the teacher trajectories (whole subjects are held out)."""


def split_files(teacher_dir: str) -> tuple[list[str], list[str]]:
    import glob
    import os
    import random
    files = sorted(glob.glob(f"{teacher_dir}/*.pt"))
    random.Random(0).shuffle(files)
    held = set(sorted({os.path.basename(f).split("_")[0] for f in files})[::20])       # 5 % of subjects
    return ([f for f in files if os.path.basename(f).split("_")[0] not in held],
            [f for f in files if os.path.basename(f).split("_")[0] in held])
