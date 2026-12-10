# Finch Tensor: Contributing Guide

Thank you for your interest in contributing! Please read the following guidelines
to help us maintain a high-quality, collaborative codebase.

## Code of Conduct

We adhere to the [Python Code of Conduct](https://policies.python.org/python.org/code-of-conduct/).

## Collaboration Practices

For those who are new to the process of contributing code, welcome! We value your
contribution, and are excited to work with you. GitHub's [pull request guide](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request)
will walk you through how to file a PR.

In this repo, please use the convention `<initials>/<branch-name>` for pull request
branch names, e.g. `ms/scheduler-pass`. This way in bash when you type your initials
`git checkout ms/` and `<tab>` you can see all your branches. We will use other names
for special purposes.

### Issues

If you find a bug or would like a new feature, you might want to consider filing a new
issue on [GitHub](https://github.com/finch-tensor/finch-tensor/issues). Before you open
a new issue, please make sure of the following:

- This should go without saying, but make sure what you are requesting is within the
  scope of this project.
- The bug/feature is still present/missing on the `main` branch on GitHub.
- A similar issue or pull request isn't already open. If one already is, it's better
  to contribute to the discussion there.
- The issue includes a description of the bug or feature.
- The issue has the appropriate label.
- For bugs, the issue includes an example that reproduces the bug or the error message
  it produces.

### Pull Requests

When you open a pull request, make sure to label it and link the issue it addresses.
Labels named `autoreview(<name>)` request a review from a bot (see
[Reviewing and Merging](#reviewing-and-merging)); don't use them to categorize.
Every pull request must also include:

- A description of what is being contributed.
- A declaration of whether LLMs were used to generate the code, and to what extent
  (see [AI Usage](#ai-usage)).

We recommend opening a draft pull request to solicit feedback early, before the work
is finished. We merge a pull request only after all CI tests pass.

Keep each pull request focused and easy to review:

- Submit every code change through a pull request. Do not push directly to `main`.
- Make one change per pull request, such as a single bug fix or a single feature.
- Match the code style of the file you edit.
- Add tests for new or fixed behavior, and update the documentation when you change
  the public API.
- Do not mix moving code with changing it, or large style changes with functional
  changes. A pure move then needs no review for correctness.
- Mark a known failing test with `pytest.mark.xfail` instead of commenting it out.
- State in the description if the pull request contains a breaking change.
- Do not squash commits while a review is in progress.
- Help reviewers by commenting on your own pull request to explain non-obvious changes.
- You are required to review at least 2 other PRs before your PR may be merged.

### AI Usage

We welcome the use of AI and LLM-assisted coding. We ask that you declare in your pull
request whether you used LLMs to generate the code, and to what extent, for example the
whole change, individual functions, or only the tests. For large pull requests with
extensive LLM-assisted code, we ask that you stack pull requests: split the work into a
sequence of smaller pull requests, each based on the branch of the previous one, so that
maintainers can review one part at a time.

### Reviewing and Merging

- A bot posts the review checklist in [.github/REVIEW_TEMPLATE.md](.github/REVIEW_TEMPLATE.md)
  on each pull request. Tick its items as you review.
- Every pull request needs one approval from someone other than its author.
- Someone with write access must request a review from a review bot by applying the
  label `autoreview(<name>)` to the PR, for example `autoreview(willow)`. A pull request
  can't merge until a bot has reviewed it. The bot reviews once each time the label is
  applied, not on each push, and removes the label when it's done, so that it can be
  applied again.
- The review bot can't review pull requests from forks, because GitHub doesn't give
  workflows from forks the repository's secrets. Push your branch to this repository
  instead, or ask a maintainer to.
- A maintainer with merge rights approves, and usually merges, pull requests from
  contributors without merge rights.
- A maintainer with merge rights merges their own pull request after another person
  approves it. Nobody else merges it.
- Phrase review comments as questions, for example "Why did you change this to X?
  Doesn't that prevent Y?"
- Use GitHub's suggested changes for small fixes.
- Stay engaged as a reviewer until the pull request is merged.

#### Adding a review bot

Each review bot runs the [Autoreview workflow](.github/workflows/autoreview.yml) with
one person's Claude Pro or Max subscription, so its reviews count against that
person's usage. Every bot posts as `claude[bot]`; the name only chooses whose
subscription pays. To add `autoreview(kyle)`, for example:

1. Kyle installs [Claude Code](https://claude.com/claude-code) and runs
   `claude setup-token`. It opens a browser to authorize, then prints a token that
   starts with `sk-ant-oat01-`. Treat it like a password; if it leaks, revoke it in
   your Claude account settings.
2. A repository admin adds the token as the Actions secret
   `CLAUDE_CODE_OAUTH_TOKEN_KYLE`, either under Settings → Secrets and variables →
   Actions → New repository secret, or with `gh secret set CLAUDE_CODE_OAUTH_TOKEN_KYLE`.
3. Add a line for the bot to `claude_code_oauth_token` in
   [autoreview.yml](.github/workflows/autoreview.yml):

   ```yaml
   claude_code_oauth_token: >-
     ${{ steps.bot.outputs.name == 'willow' && secrets.CLAUDE_CODE_OAUTH_TOKEN_WILLOW
     || steps.bot.outputs.name == 'kyle' && secrets.CLAUDE_CODE_OAUTH_TOKEN_KYLE
     || '' }}
   ```

4. Someone with write access creates the label `autoreview(kyle)`, either under
   Issues → Labels → New label, or with
   `gh label create "autoreview(kyle)" --description "Request a review from Kyle's Claude"`.
5. Once these changes are on `main`, apply the label `autoreview(kyle)` to a pull
   request.

Bot names use lowercase letters and digits only. The Claude GitHub app must be
installed on the repository, which a repository admin does once at
<https://github.com/apps/claude>. If the repository is transferred or renamed, the
installation doesn't carry over, so install it again.

If a review fails, look for these errors in the Autoreview run log:

- `Claude Code is not installed on this repository`: install the Claude GitHub app.
- `Either ANTHROPIC_API_KEY, CLAUDE_CODE_OAUTH_TOKEN, or workload identity federation
  is required`: the bot has no line in `autoreview.yml`, or its secret is missing or
  misspelled.
- `Resource not accessible by integration`: the workflow is missing the
  `pull-requests: write` permission.

This setup follows [Automate Your PR Reviews with Claude: A Complete Setup
Guide](https://mrkivan820.medium.com/automate-your-pr-reviews-with-claude-a-complete-setup-guide-a78169ec7964).

### Releases

`finch-tensor` follows [semantic versioning](https://semver.org/). Before version 1.0, a
breaking change increments the minor version (for example 0.7.0 to 0.8.0), and any other
change increments the patch version (for example 0.7.0 to 0.7.1). Adding a deprecation
is not breaking, but removing a deprecated function is.

We release soon after a bug fix is merged and time breaking releases with care, because
every breaking release costs downstream users work. The following changes are not
breaking:

- Fixing behavior that contradicts the documentation or is clearly wrong.
- Changing anything outside the public API, which consists of the names in `__all__` of
  the top-level `__init__.py`.
- Changing the text of an error message, or raising a non-error result where an
  undocumented exception was raised before.
- Changing the exact floating-point results of a computation.
- Adding new public names.
- Changing how objects print.

If a release breaks the public API by accident, revert the breaking change, release a
patch version, and then either reintroduce the change in a non-breaking form or release
it as a breaking version.

### Becoming a Collaborator

We grant merge rights to contributors who have opened several pull requests, reviewed
several pull requests constructively, and taken part in issue discussions. If you meet
these criteria, ask a maintainer to add you.

The pull request, review, release, and collaborator practices in this section are
adapted from [ColPrac: Contributor's Guide on Collaborative Practices for Community
Packages](https://docs.sciml.ai/ColPrac/stable/) by [SciML](https://sciml.ai/).

## Developer Interface

Finch uses [Pixi](https://pixi.prefix.dev) for development.

See below for how to perform development tasks via `pixi run`, which will install Finch and its development dependencies as needed.

### Publishing

The "Publish" GitHub Action is a manual workflow for publishing Python packages to
PyPI using Pixi. It handles the version management based on the `pyproject.toml`
file and automates tagging and creating GitHub releases.

#### Version Update

Before initiating the "Publish" action, update the package's version number in `pyproject.toml`.
Follow semantic versioning guidelines for this update.

#### Triggering the Action

The action is triggered manually. Once the version in `pyproject.toml` is updated,
manually start the "Publish" action from the GitHub repository's Actions tab.

#### Process and Outcomes

On successful execution, the action publishes the package to PyPI and tags
the release in the GitHub repository. If the version number is not updated,
the action fails to publish to PyPI, and no tagging or release is done. In
case of failure, correct the version number and rerun the action.

#### Best Practices

- Ensure the version number in `pyproject.toml` is updated before triggering the action.
- Regularly check action logs for successful completion or to identify issues.

### Pre-commit hooks

Pull requests must pass some formatting, linting, and typing checks before we can
merge them. These checks can be run automatically before you make commits, which
is why they are sometimes called "pre-commit hooks". We use [prek](https://prek.j178.dev)
to run these checks.

To install pre-commit hooks to run before committing, run:
```bash
pixi run pre-commit-install
```
If you prefer to instead run pre-commit hooks manually, run:
```bash
pixi run pre-commit
```

### Testing

Finch uses [pytest](https://docs.pytest.org/en/latest/) for testing. To run the
tests:

```bash
pixi run test
# or to test with the mininum supported Python version:
pixi run --environment=mindeps test
# or to test the C backend:
pixi run test-c
# or to test the MLIR backend:
pixi run test-mlir
# or to test the Julia backend:
pixi run test-julia
```

- Tests are located in the `tests/` directory at the project root.
- Write thorough tests for your new features and bug fixes.

#### Optional Static Type Checking

The usual test command also runs [ty](https://github.com/astral-sh/ty) to check for type errors, so you shouldn't need to run it manually.
In case you do need to run ty manually, you can do so with:

```bash
pixi run type-check
```

In order to fix type checking failures, try the following, in order:

1. Try to fix the type error by adding/modifying type annotations or fixing the code.
2. Add `assert isinstance(...)` checks to the code to ensure the type is correct.
3. If the type error persists, try to add an [ignore comment](https://docs.astral.sh/ty/suppression/) to suppress the error.

Sometimes, these may need to be combined.

#### Optional Array API Tests
The usual test command also runs the Array API test to check for compliance with the Array API standard, so you shouldn't need to run it manually.
In case you do need to run the Array API tests manually, you can do so with:

```bash
pixi run array-api-tests
```

#### Regression Tests

`pytest-regression` is used to ensure that compiler outputs remain consistent across
changes, and to better understand the impacts of compiler changes on the test outputs.
To regenerate regression test outputs, run pytest with the `--regen-all` flag. Those
who are curious can consult the [`pytest-regression` docs](https://pytest-regressions.readthedocs.io/en/latest/overview.html#using-data-regression).

### Documentation
We build documentation using [Zensical](https://zensical.org/). You can generate the
documentation locally by running:

```bash
pixi run build-docs
```

After running this command, the documentation will be generated in the `site/` directory. You can view it by opening `site/index.html` in your browser. You can also serve the documentation locally using a simple HTTP server, using the following command:

```bash
pixi run serve-docs
```

After running this command, the documentation will be served locally at [http://localhost:8000/](http://localhost:8000/).

## Development & Code Style

### Finch Assembly VS Code extension

When your Finch Assembly code is becoming unintelligible due to size and verbosity
of assembly nodes we recommend using Finch Assembly parser for Python's multiline
strings. It supports a custom language for constructing assembly nodes in a more
concise manner.

```py
code = """finch
    for (i in 0 : last_idx - 1)
        arr[i + 1] += arr[i]
    end
"""

asm_node = parse_assembly(expr, vars)
```

There is a dedicated Finch Assembly VS Code extension for highlighting any multiline
string starting with a `finch` tag. The extension is not yet available on VS Code marketplace.
You can download it here: [vscode-finch-assembly](https://github.com/finch-tensor/vscode-finch-assembly/releases).

### Assertions and Validation

- **Do not use `assert` statements for user-facing validation.**
    - `assert` statements are removed when Python is run with the `-O` (optimize) flag.
    - Use explicit error handling (e.g., `if ...: raise ValueError(...)`) for all
      user-facing functions, following the [array API specification](https://data-apis.org/array-api/latest/).
    - User-facing functions are anything exposed from `__all__` in the toplevel `__init__.py`.
- `assert` statements may be used for internal debugging, invariants, and sanity checks
  that are not critical to production behavior.

### Getters and Setters
- Use `@property` decorators for getters and setters.
- This means you may need to define a private `_foo` attribute in your dataclass to
  implement the `foo` property.
- Avoid using `get_` and `set_` prefixes in method names.
- `get_` and `set_` prefixes are allowed for global getters and setters, such as
  `util.get_version()`.

### Path Handling
- **Use `pathlib.Path` instead of `os.path` for file and directory operations.**
- `pathlib.Path` provides a more modern interface for path manipulation.
- It's cross-platform by default and more readable than string-based `os.path` operations.
- Example: Use `Path("dir") / "file.txt"` instead of `os.path.join("dir", "file.txt")`.

### Compiler Passes
- In general, each compiler pass should be implemented as a separate callable class,
  inheriting from some subclass of `finch.symbolic.Stage`.
- Each pass should have a clear, single, documented responsibility.
- Try to separate passes that do different things into different classes, rather than
  building an all-in-one monolithic pass.
- Files which involve more than one IR should not import the AST nodes of one IR into
  the file directly. For clarity, nodes of both IRs should be referred to with
  qualified names, e.g. `lgc.Plan` and `ntn.Loop`.

### Debugging with Verbose Logging

Finch uses Python's standard `logging` module for debug output. To enable verbose
logging and inspect internal compiler stages (e.g., Logic IR before/after optimization,
Assembly IR, generated code), configure a logger handler using the helpers in
`finch.util.logging`.

#### Quick start

```python
import logging
from finch.util.logging import get_logger_handler, FORMAT

# Show all Finch debug output
handler = get_logger_handler("root")
logging.basicConfig(level=logging.DEBUG, handlers=[handler], format=FORMAT)
```

#### Filtering by compilation stage

The `compilation_stage` field is hierarchical. You can filter to a subset of stages
by passing a dotted pattern to `get_logger_handler`. Patterns can be combined with
a comma (`,`).

| Stage | Full name | Abbreviation |
|---|---|---|
| All stages | `root` | `r` |
| Logic IR (all) | `root.logic` | `r.l` |
| Logic IR before optimization | `root.logic.pre-opt` | `r.l.pre` |
| Logic IR after optimization | `root.logic.post-opt` | `r.l.post` |
| Notation IR | `root.notation` | `r.n` |
| Assembly IR | `root.assembly` | `r.a` |
| Galley optimizer | `root.galley` | `r.g` |
| All codegen | `root.codegen` | `r.c` |
| C backend | `root.codegen.c-backend` | `r.c.cb` |
| Numba backend | `root.codegen.numba-backend` | `r.c.nb` |

Example — show only the Logic IR after optimization and Numba-generated code:

```python
import logging
from finch.util.logging import get_logger_handler, FORMAT

handler = get_logger_handler("r.l.post,r.c.nb")
logging.basicConfig(level=logging.DEBUG, handlers=[handler], format=FORMAT)
```
