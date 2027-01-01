# Agent instructions for documentation and API changes

Follow the existing [documentation types](../docs/source/contributing/documentation.md#documentation-types)
when choosing a page and its scope.

Before writing or delegating documentation, identify a specific user question that
existing documentation does not answer. A new feature does not automatically justify
a new section. Keep general instructions in shared guides and API details in
docstrings. During the final diff review, remove additions that repeat existing
coverage.

## GUI documentation

Keep the answer where readers expect it. Edit the existing section first. Preserve
page paths, headings, section order, labels, and useful links unless the current
location causes a specific problem. If a topic moves, check how a reader who knows
the old location will find it.

- **How-to guides.** Start with the task on the reader's own data. Number steps when
  order matters. Group related actions. Keep prerequisites, choices, and checks that
  affect the result. Cut routine clicks and generic advice to inspect the result.
- **Reference.** Organize by tool and feature. Describe what a setting controls,
  when it applies, and how it interacts with other settings. Use a table for choices
  or shortcuts and prose for a connected explanation. State shared conventions once,
  such as the macOS modifier keys. Put exceptions next to the affected command.
- **Contributor guides.** Give the required interface and a minimal runnable
  implementation. Keep optional features under their own headings. Explain when to
  call each method or signal and what the framework handles. Link to real tools for
  more involved cases.

Readers may be new to ARPES. Use standard terminology and briefly explain the
physics needed to choose a setting or interpret a result. State units directly.
Keep a short example only if it resolves an ambiguity. Reserve worked datasets and
extended scenarios for tutorials.

Check the controls, tooltips, and warnings against the implementation. Use the
visible labels and name gestures that are hard to discover. Omit details the
interface already makes clear. Before finishing, check that a reader can complete
each task without following an unrelated example and can still look up the
original topics. Verify code samples and any behavior that changed since the
previous guide.

## Writing explanations

Build an explanation around a concrete user question or physical situation. Explain
the relevant relation or design choice, then connect it to the user's interpretation
or decision. Introduce equations after their purpose is clear, and define their symbols
and assumptions. Shortening text must preserve the reasoning that connects the facts.

Use connected paragraphs for causal reasoning, tables and lists for comparisons or
independent facts, and focused figures when they clarify a relationship. Include
implementation details and caveats only when they affect the interpretation or decision
being explained. Before finalizing, check that each paragraph helps the reader
understand why the behavior occurs or when it matters.

## Terminology and API changes

Read related pages to reuse their established terms and notation. Check equations
against the stated dimensions, units, and assumptions. Describe visible objects and
actions in concrete terms.

For public API behavior changes, add a `versionchanged` directive in the relevant
docstring or page. Verify the next release version; behavior changes will usually use
the next minor version. Use `versionchanged` and `versionadded` sparingly, when use on
older versions would be confusing or give ambiguous errors.

When moving or renaming pages, add redirects to `rediraffe_redirects` in
`docs/source/conf.py`.
When changing analysis guidance or pages linked by the repository's
[ARPES analysis skill](../skills/arpes-analysis/SKILL.md), check its guidance and affected
references for consistency. Update them when needed.
