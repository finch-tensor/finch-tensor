# Agent PR Review Instructions
Your review should happen in a new agent with a fresh context. It should have the following three stages:
1. PR Analysis and Code Base Exploration
2. Correctness Check
3. Minimality Check
4. Duplication of Functionality Check

At the end of each stage, you should write a very concise summary of your findings.

## PR Analysis and Code Base Exploration
In this stage, you should begin by reading the PR description. Then, you should diff the PR against the target branch. This will identify which files and classes have been changed. At this point, you should explore the code base widely to identify any unchanged areas in the code base which may be affected by these changes. During this phase, read at least 15 files.

After you have considered the wider context, you should write a concise description of what the PR changes in the library and what its intended benefit is.

## Correctness Check
During the correctness check, you have two objectives. First, you should consider any existing functionality that the change may have broken. Try out various minimal, fast tests, but do not commit them. Second, you should verify that the intended benefit of the change is working (e.g. does the new rewrite fire when it should, does the parallel implementation result in a parallel speedup, etc.). During this, you should consider the scope of the intended benefit and the scope of the realized benefit (e.g. does it solve the problem in all cases or only in a small subset?).

## Minimality Check
We would like PRs with a minimal LOC change. In particular, any PR with > 500 LOC should be viewed skeptically. During this check, you should consider whether the code changes are the minimal necessary set of changes to achieve the goal. If not, note places in the PR which do not appear to support the goal. Second, if the PR appears to be solving multiple problems at a time, suggest a strategy for splitting the PR into a stack of smaller PRs. Third, we would like to avoid unnecessary tests. Examine the test suite and determine which tests are least useful to the repository on the whole.

## Duplication of Functionality Check
This code base often solves similar problems in different aspects of the system. Where possible, we want to ensure that we are sharing functionality and deduplicating our efforts. Consider the major changes being made in this PR and search for other places in the code that provide similar functionality. If there is broad overlap, point this out in your comment.