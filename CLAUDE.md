# CLAUDE.md

## Git workflow

- At the start of every session, before any other work: run `git fetch --all --prune`, report the current branch and whether it is behind/ahead of its remote, and pull any remote updates for the current branch with `git pull --ff-only`. Never create a merge commit or rebase without asking first.
- All work happens on `dev`. Never commit directly to `main`.
- `main` only receives changes by a fast-forward merge from `dev`, and only after Hugh explicitly says the work is verified good. Never merge to `main` or push to `main` on your own initiative.
- Do not push unless asked.
- If `dev` and `main` have diverged, or a pull would conflict, stop and show the situation before touching anything.
