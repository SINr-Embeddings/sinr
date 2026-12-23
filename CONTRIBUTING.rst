.. highlight:: shell

============
Contributing
============

Contributions are welcome, and they are greatly appreciated! Every little bit
helps, and credit will always be given.

You can contribute in many ways:

Types of Contributions
----------------------

Report Bugs
~~~~~~~~~~~

Report bugs at https://github.com/thibault.prouteau/sinr_embeddings/issues.

If you are reporting a bug, please include:

* Your operating system name and version.
* Any details about your local setup that might be helpful in troubleshooting.
* Detailed steps to reproduce the bug.

Fix Bugs
~~~~~~~~

Look through the GitHub issues for bugs. Anything tagged with "bug" and "help
wanted" is open to whoever wants to implement it.

Implement Features
~~~~~~~~~~~~~~~~~~

Look through the GitHub issues for features. Anything tagged with "enhancement"
and "help wanted" is open to whoever wants to implement it.

Write Documentation
~~~~~~~~~~~~~~~~~~~

SINr Embeddings could always use more documentation, whether as part of the
official SINr Embeddings docs, in docstrings, or even on the web in blog posts,
articles, and such.

Submit Feedback
~~~~~~~~~~~~~~~

The best way to send feedback is to file an issue at https://github.com/thibault.prouteau/sinr_embeddings/issues.

If you are proposing a feature:

* Explain in detail how it would work.
* Keep the scope as narrow as possible, to make it easier to implement.
* Remember that this is a volunteer-driven project, and that contributions
  are welcome :)

Get Started!
------------

Ready to contribute? Here's how to set up `sinr` for local development.

1. Fork the `sinr` repo on GitHub.
2. Clone your fork locally::

    $ git clone git@github.com:your_name_here/sinr.git

3. Install your local copy in editable mode, in a virtual environment, with all the optional dependencies
   and the development tools (Python 3.10 or later)::

    $ cd sinr/
    $ python -m venv .venv && source .venv/bin/activate
    $ pip install -e ".[all,dev]"
    $ python -m spacy download en_core_web_sm  # only for the preprocessing tests
    $ pip install pre-commit && pre-commit install

   ``pre-commit install`` runs ruff (bug-finding rules) and codespell on the files of each commit.

4. Create a branch from ``dev`` for local development::

    $ git checkout -b name-of-your-bugfix-or-feature dev

   Now you can make your changes locally.

5. When you're done making changes, check that your changes pass the linters and the tests::

    $ pre-commit run --all-files
    $ pytest -m "not network"   # add tests that download data with: pytest

6. Commit your changes and push your branch to GitHub::

    $ git add .
    $ git commit -m "Your detailed description of your changes."
    $ git push origin name-of-your-bugfix-or-feature

7. Submit a pull request to the ``dev`` branch through the GitHub website.

Pull Request Guidelines
-----------------------

Before you submit a pull request, check that it meets these guidelines:

1. The pull request should include tests.
2. If the pull request adds functionality, the docs should be updated. Put
   your new functionality into a function with a docstring, and add the
   feature to the list in README.rst.
3. The continuous integration must pass: linters, tests on Linux, macOS and Windows for Python 3.10 to 3.13,
   and tests with the minimal versions of the dependencies declared in ``pyproject.toml``.
4. If the outputs of SINr change on purpose, update the frozen references of ``tests/data``
   (see ``tests/data/README.md``) and explain why in the pull request.

Tips
----

To run a subset of tests::

    $ pytest tests/test_sinr_workflow.py
    $ pytest tests/test_regression.py -k transfer

To compare the speed and the outputs of two versions, see ``benchmarks/README.md``.

Deploying
---------

A reminder for the maintainers on how to deploy.
Make sure all your changes are committed (including an entry in HISTORY.rst).
Then run::

$ bump2version patch # possible: major / minor / patch
$ git push
$ git push --tags

Travis will then deploy to PyPI if tests pass.
