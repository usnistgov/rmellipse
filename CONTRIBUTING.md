Welcome to **Rocky Mountain Ellipse**, an uncertainty-propagation suite built by a small
group of metrologists, physicists, and engineers, designed with high-dimension problems in mind.

We're big enough to need some coordination and small enough to keep it light. This page is the whole process.

# Ways to help
- **Found a bug?** Open an issue, and a fix if you can.
- **Something working well?** Consider writing it up as a documentation example.
- **Want to change the code?** Decide whether it needs a proposal (below), then open a merge request.

# Does it need a proposal?
**Probably yes** if it:
- adds to or changes the public API
- changes the saved file format
- changes numeric results (other than bugfixes)
- would bump the major/minor version
- spans many classes or files

**Probably not** for bugfixes, cleanups, or internal changes. Just open a merge request.
(Watch out though: is someone relying on that "bug"? See [Hyrum's Law](https://www.hyrumslaw.com/).)

# Proposals
1. **Check** the `Proposal` issues first (click on: ~Proposal to see them). Your idea may already be there.
2. **Open an issue**. A paragraph or a pseudocode sample is plenty to start with.
3. **Discuss** in the comments. The author keeps the description up to date as the idea develops.
4. **Bring it to a meeting** when it's ready.
5. **Decide.** If accepted, swap the label to `Accepted` and note it at the top. If not, close the issue with a short reason.
6. **Implement.** Link the issue in your merge requests (`Closes #123` or `Related to #123`).
   Move useful material (motivation, examples) into the docs.

# Changing this process
Open a proposal.

# Resources
- [Readme Driven Development](https://gist.github.com/stefanbirkner/835b7d0c498b4026f65a), close to the spirit we're after
- [GitLab Flavored Markdown](https://docs.gitlab.com/user/markdown/), including Mermaid diagrams


# Sample proposal template:

~~~markdown
<!-- Fill in what's useful and delete the rest. A short proposal is fine. -->

## Why?
<!-- What's the problem, and who does it affect? -->

## What would it look like?
<!-- Code or pseudocode samples are great. How is it done today, and how would it be done with this? -->

## What does "done" look like?
<!-- e.g. "load() works on both .bin and .dat files" -->

## What does it touch?
<!-- Which parts of the codebase? Could it break things or change numeric results? -->

## Related issues

## Add a diagram if you want:
```mermaid
graph TD
  A-->B;
  A-->C;
  B-->D;
  C-->D;
```
~~~



