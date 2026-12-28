# Python documentation

The python documentation uses *Sphinx* to generate the docs, *nbsphinx* to convert the jupyter notebooks to markdown, and *Furo* as the Sphinx template.

The docs need Python 3.13 or later. Install the Python dependencies from the
repository root with
`uv sync --locked --python 3.13 --extra docs --extra all`. Also install *Quarto*, *Pandoc*,
and *Graphviz* separately; the GitHub documentation workflows install these
tools before building.

The Makefile copies the example notebooks into the docs source tree, runs
Sphinx, and removes the temporary notebook copies. HTML builds also run
`generate_example_reports.py` to render the ADM Health Check and Naive Bayes
Model Report from the shared synthetic sample. The report examples omit the
end date, so their data ends on the most recent completed Sunday in UTC.
They include no customer data.

## Creating locally

To generate a new version of the docs, simply navigate to the top-level folder and run the following command:

`(cd python/docs && make html SPHINXOPTS="-W --keep-going")`

The resulting site is in `python/docs/build/html/`. The report HTML files
are generated into `source/_static/reports/`. After the build, they replace the
`example_health_check.html` and `example_model_report.html` stub pages, so the
Examples navigation opens the reports directly. They are HTML pages with local assets
inlined and JavaScript libraries loaded from CDNs, not committed outputs or ZIP
downloads. Viewing them requires an internet connection. Rendering errors fail
the build.

Non-HTML targets such as `make clean` do not render reports.

## To add new content:

1. Copy the notebooks/articles by editing the Makefile
2. Include the new article via the index.rst file in the docs/source folder

## Versioned publishing

The docs are published to GitHub Pages under per-version subdirectories:

```text
https://<owner>.github.io/<repo>/latest/   ← full copy of the preferred release
https://<owner>.github.io/<repo>/dev/      ← built from master
https://<owner>.github.io/<repo>/5.1.0/    ← built from tag V5.1.0
https://<owner>.github.io/<repo>/5.0.0/    ← built from tag V5.0.0
```

The root URL redirects to `/latest/`, which serves a full copy of the latest
version that has made it to PyPI (not `dev/`). Because `/latest/` is a complete
copy rather than a redirect, browsing within `/latest/` keeps all page URLs
under `/latest/...` so shared links stay current across future releases.
Numbered release directories (`5.1.0/`, `5.0.0/`, etc.) and `dev/` remain
published and selectable via the sidebar version switcher.

Use `/latest/...` in README text, issue templates, and other durable links when
you want a direct page URL without embedding a concrete version.

The deploy workflow (`.github/workflows/Docs deploy.yml`) publishes to a
`gh-pages` branch using `peaceiris/actions-gh-pages`. It runs on:

- pushes to `master` → builds into `dev/`
- pushes of tags matching `V*` or `v*` → builds into `<semver>/` (the leading
  `V`/`v` is stripped)
- manual dispatches → rebuild the selected branch or tag, or backfill an older
  tag by supplying `source_ref`

After each deploy, `python/docs/versioned_docs.py` regenerates:

- `versions.json`, consumed by the sidebar switcher (routing the preferred
  release to `/latest/`)
- the root `index.html` redirect, pointed at `/latest/` (falling back to `dev/`
  only when no preferred release exists)
- a full copy of the preferred release under `/latest/`, plus root-level legacy
  page redirects pointing to `/latest/...`

The sidebar switcher is intentionally narrower than the published `gh-pages`
tree: it shows `dev`, stable releases, and at most the newest prerelease for
each unreleased base version. Helper roots such as `/articles/`, `/autoapi/`,
and `/latest/` are excluded as separate selector entries (the preferred release
entry routes to `/latest/`).

`Python release.yml` triggers a second docs deploy after PyPI publish completes,
so the redirect flips to the newly-released version only once PyPI has the
package.

### Backfilling older tags

Older tags that already existed before this workflow lands will not publish
automatically. To backfill them:

1. Open **Actions → Build & Deploy docs → Run workflow**
2. Run it from the branch that contains this workflow
3. Set `source_ref` to the historical tag, for example `V4.7.1`
4. Leave `publish_slug` empty unless you need a non-standard output directory

The workflow checks out that tag for the build, publishes into the normalized
slug (`4.7.1/` for `V4.7.1`), and then refreshes `versions.json` plus the root
redirect.

Backfilled versions use the tagged repository contents for code and notebooks,
but the build overlays the current docs publishing scaffolding (`conf.py` plus
the version-switcher assets/templates). That keeps historical API/content
accurate while still giving older published versions the modern switcher UI.
The report generator and its navigation pages are not overlaid: historical
versions retain their own examples rather than receiving reports generated by
a newer library.

### Local testing of the switcher

`make html` produces a self-contained build under `build/html/`. The switcher
gracefully no-ops when there is no sibling `versions.json`. To preview the
populated dropdown locally, drop a fake manifest one directory above the build
and serve from there:

```bash
(cd python/docs && make html)
mkdir -p /tmp-or-anywhere/site/dev
cp -r python/docs/build/html/. /tmp-or-anywhere/site/dev/
cat > /tmp-or-anywhere/site/versions.json <<'JSON'
[
  {"version": "dev", "url": "/dev/", "preferred": false},
  {"version": "5.1.0", "url": "/latest/", "preferred": true}
]
JSON
python -m http.server -d /tmp-or-anywhere/site
```

Substitute any scratch directory for `/tmp-or-anywhere`.
