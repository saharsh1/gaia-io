# Git hooks

`pre-commit` refuses a commit when a staged file (added, copied or modified)
breaks one of these rules.

1. **Data file type.** The name ends in `.fits`, `.fit`, `.fits.gz`, `.csv`,
   `.ecsv`, `.vot`, `.votable`, `.parquet`, `.h5`, `.hdf5`, `.pkl`, `.pickle`,
   `.npy`, `.npz` or `.zip`, in any letter case.
2. **Secret or per-machine file.** The name starts with `credentials` (except
   `credentials.example.txt`), or matches `*.local.*`.
3. **Size.** The staged file is larger than 500000 bytes.

The hook prints one line per refused file and exits with code 1. A file name
that holds a new-line character is not handled.

Install it once per clone with one command:

```bash
git config core.hooksPath tools/git-hooks
```

Git runs a hook only if the file is executable. If the hook does not run, make
it executable with `chmod +x tools/git-hooks/pre-commit`.

The hook is a second line of defence. The first is `.gitignore`, which
already lists these file types. The hook catches a file that was added with
`git add -f`, or that a rule in `.gitignore` missed.
