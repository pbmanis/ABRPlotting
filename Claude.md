## ABR Plotting — Claude Code context


## Project overview
Python package for analyzing ABR data collected with pyabr3 or the old ABR4 (matlab) program. 
This analyzer can read data from either program, and provide both data and plots that show waveforms, thresholds, and some standard analyzes. 


## Versioning
- The version format for this will use the year.mo.date.patch. Thus, the first version as of today would be 2026.12.9.0. This shoud follow the imporlib.metadata format. The version number should appear in the top bar of any tool/gui that is in the program, and in any cli tool that is run as an initial banner for the tool. Likewise, the (short) git hash for the current commit should be included after the version number. 
- Update versions based on the date, and increment the "patch" according to the commmits. 
- Versions should be held in the pyproject.toml as the sole source of truth. 


## Energy Use
- Do not explore large spaces in the solution landscape just because it is possible. Focus looking for solutions efficiently.


## Coding conventions
- Never execute git commands.
- Never delete a file or directory.
- Never touch or modify files except for the python files and code (do not touch data files).
- Always ask before making any change to a source file, and make changes incrementally (ask for every change, even if they are related).
- When fixing a bug, comment out the original line(s) rather than deleting,
  and add a comment `# bug fixed YYYY-MM-DD: <reason>` above the replacement code.
- Use American, not British spellings.
- Think before coding. State assumptions. If request is ambiguous, ask. If a simpler approach would work and exists, push back. Stop if you are confused, name what is unclear, and do not just pick one interpretation and run.
- Simplicity first. Write minimum code that solves the problem. No speculative abstractions. No flexibility unless specifically requested. 
- Make surgical changes. Touch only what the task requires. Do not refactor what is already working unless specifically asked. 
- Turn vague instructions into verifiable targets before writing a line. "Add validation" becomes "write tests for invalid inputs, then make them pass".
- Do not write 1 or 2 -line functions, unless the function will be called from  more than 3 places in the code.
   

## Documentation
- All functions/methods/classes should be documented with standard numpy-style docstrings. Do not change the text (descriptions) in existing docstrings. 
- Type all variables and define the return values. 
- I will ask you to check the docstrings at the start of your involvment in helping with this code base, and to make sure that the internal documentation matches the erquirements just described. After this requiest, I will ask you to build a docs directory with Sphinx that provides both user and API documentation. 
- Update the documentation with changes that are implemented and pass tests, but do this only when asked (something like "Update documentation"); this will include updating the docs directory.


## Testing / running
- No automated test suite covers the data pipeline end-to-end yet.
- "python test.py" tests specific key parts of the code and should be run after any change that might affect the results.
- `uv` is used for dependency management (`uv.lock`, `pyproject.toml`).
- Python 3.13 or 3.14 (if the libraries used are supported under 3.14) is required (pinned in `pyproject.toml`).


## Testing convention — REQUIRED after code changes
After editing any file in the following directories, run the relevant tests
before reporting a task complete:
- Tests live in a separate `tests/` directory, following standard pytest conventions
  (`test_*.py` files, `test_*` functions).
- Top-level tests go directly in `tests/`; tests specific to the `src`, `tools` and `utils`
  folders go in matching subdirectories (`tests/src/`, `tests/tools/`, `tests/utils/`).


## Formating
- Use ruff for formatting checks and corrections. Use a line length of 100 characters. 
- Fix formatting issues carefully, but silently. 
- Ask questions if the formatting has a potential effect on how the code is interpreted and executed.


## Debugging
- Test for errors in logical conditions first (program flow, early termination, completeness, ambiguous conditions).
- Examine calculations for potential floating point errors.
- Rely on primary documentation for imported modules, not discussion boards.
- When looking for bugs/problems, and suggesting tests, explain why examining and testing specific scripts/sources is necessary.
- When potential bugs or fixes are found, the first action should always be to explain and ask before edits. 
- When debugging GUI-based interactions, always check the GUI for correctness first, before examining underlying computations.
- When debugging processes that file in a parallelization, it may be necessary to test a non-parallel version of the computation to pinpoint the actual error.
