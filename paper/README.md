# One update per command

The [working paper](one_update.pdf) brings the controlled tests and their limitations together. Its [source](one_update.typ) reads compact result tables and images directly. The [experiment log](../notes/sweep_log.md) and [protocols](../notes/sweeps.md) include the pilots, complete model panels and decisions.

Rebuild from the repository root with the Python package typst 0.15.2 and DejaVu Sans installed. Typst includes the Libertinus Serif body face. These typesetting tools are separate from the model dependencies.

~~~sh
python -c 'import typst; typst.compile("paper/one_update.typ", output="paper/one_update.pdf", root=".", timestamp=0)'
~~~

The summary describes these particular studies, their fixed comparisons and later diagnostics. All durations and performance figures refer to the stated hardware and implementations.
