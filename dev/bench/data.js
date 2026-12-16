window.BENCHMARK_DATA = {
  "lastUpdate": 1797436550214,
  "repoUrl": "https://github.com/e11bio/volara",
  "entries": {
    "volara": [
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "228b2b55c16780578944037d9a48605530f3bdc0",
          "message": "Run coverage from pytest addopts (#96)\n\n* Run coverage from pytest addopts so a bare `uv run pytest` is the CI command\n\n`[tool.pytest.ini_options] addopts` now carries `--cov --cov-report=term-missing`,\nso the README's `uv run pytest` prints the coverage table and enforces\n`[tool.coverage.report] fail_under` the same way CI does. The CI step drops the\nflags it no longer needs. A single-file run can skip the floor with `--no-cov`.\n\nCo-Authored-By: Claude Mythos 5.1 <noreply@anthropic.com>\n\n* Track import time and test duration across commits\n\nThe tests job times its own `uv run pytest`, measures the cold import of\nthe package's headline modules (benchmarks/run.py), and uploads the two\nnumbers as an artifact from one matrix cell. The benchmark workflow runs\nwhen a tests run on main completes, downloads that artifact, creates the\ngh-pages branch if it is missing, and publishes with github-action-benchmark\nto gh-pages:dev/bench, with a comparison table in the job summary and a\ncommit comment when a metric gets 1.5x worse. The docs gain a Benchmarks\npage that charts every metric from that data, one line per metric with the\ncommit on hover and click; the docs workflow now runs after each benchmark\nrun and copies dev/bench from gh-pages into the deployed site, so the\ncharts carry the newest point and the action's own dashboard keeps its URL.\nNothing runs the test suite twice.\n\nCo-Authored-By: Claude Mythos 5.1 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Mythos 5.1 <noreply@anthropic.com>",
          "timestamp": "2026-11-05T03:35:31Z",
          "url": "https://github.com/e11bio/volara/commit/228b2b55c16780578944037d9a48605530f3bdc0"
        },
        "date": 1793850256250,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1657.221,
            "range": "± 133.354",
            "unit": "ms",
            "extra": "interpreter startup 16.7 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 46.471,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Will",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "Will",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "id": "e2e558f56698ac46e4dc99cc52a2423e8b2f682b",
          "message": "Keep the task out of the worker spawn closure\n\n`BlockwiseTask.worker_func` built its spawn function over `self`, so daisy\npickled the whole task into every driver-side worker helper and each\nhelper imported the task's module graph: about 1 GB of driver RAM per\nworker slot on a Predict task, 100 GB for 130 slurm workers, while the\nhelper only runs `sbatch --wait`. The closure now captures the worker\nconfig, the config file path and the task name, which is all the command\nneeds; the cluster job still rebuilds the task from the config file. A\nregression test checks the closure's free variables, and the SlurmWorker\ndocstring says why `num_workers` should match what the queue can grant.\n\nFixes #95\n\nCo-Authored-By: Claude Mythos 5.1 <noreply@anthropic.com>",
          "timestamp": "2026-11-05T03:43:48Z",
          "url": "https://github.com/e11bio/volara/commit/e2e558f56698ac46e4dc99cc52a2423e8b2f682b"
        },
        "date": 1793850590047,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 2281.174,
            "range": "± 37.662",
            "unit": "ms",
            "extra": "interpreter startup 25.9 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 58.957,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "e41b26c02113bc24c7c281a7aea50402ebc5922b",
          "message": "Build docs on pull requests and deploy them on version tags (#98)\n\n* Build docs on pull requests and deploy them on version tags\n\nThe docs workflow ran after every benchmark run on main and deployed each\ntime. It now builds on every pull request without deploying, deploys on a\nv* tag push, and can be redeployed by hand, so the site describes the\nreleased version. The benchmark charts are still copied from gh-pages at\ndeploy time, so they refresh at each release.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* Run the lowest-direct test leg against the declared floors\n\nThe resolution mode was passed to `uv sync` only. The next step, a plain\n`uv run pytest`, saw a lockfile written in another mode, re-resolved to the\nnewest versions and replaced the environment, so the leg named\nlowest-direct tested unlocked newest versions instead. The mode is now set\nonce as UV_RESOLUTION for the whole job.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-10T23:50:00Z",
          "url": "https://github.com/e11bio/volara/commit/e41b26c02113bc24c7c281a7aea50402ebc5922b"
        },
        "date": 1794354992866,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1570.189,
            "range": "± 22.58",
            "unit": "ms",
            "extra": "interpreter startup 18.4 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 47.903,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "b545593a8458bfd0b26c850e9293b93c17e7e762",
          "message": "Bump version to 2.1.0 (#99)\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-10T23:58:55Z",
          "url": "https://github.com/e11bio/volara/commit/b545593a8458bfd0b26c850e9293b93c17e7e762"
        },
        "date": 1794355570412,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1713.885,
            "range": "± 30.667",
            "unit": "ms",
            "extra": "interpreter startup 19.6 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 47.293,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Will",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "Will",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "id": "1d6c739922a133b7a4dedb8bdcbd774f0d1c423b",
          "message": "Draw the benchmark charts on pages that load require.js\n\njupyter-sphinx puts require.js on every docs page. With an AMD loader\npresent, the Chart.js bundle registers as an AMD module and never sets\nthe global Chart, so benchmarks.js failed at new Chart() and the page\nstayed empty although the data was deployed. Hide define while Chart.js\nloads and restore it afterwards.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-11T16:17:17Z",
          "url": "https://github.com/e11bio/volara/commit/1d6c739922a133b7a4dedb8bdcbd774f0d1c423b"
        },
        "date": 1794414243110,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1541.987,
            "range": "± 102.594",
            "unit": "ms",
            "extra": "interpreter startup 15.2 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 39.417,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "6adc55a273350ee0b1d02c42181fef88c6f04f5b",
          "message": "Load cloud-volume on first use and exclude its broken 12.16.0 release (#102)\n\ncloud-volume 12.16.0 imports crackle at module level without requiring\ncrackle-codec, so `import volara` failed on a fresh install. Only\nCloudVolumeWrapper needs cloud-volume: it is now loaded with lazy_loader\non first use, so importing volara no longer imports it, and 12.16.0 is\nexcluded from the dependency range.\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-11T19:03:27Z",
          "url": "https://github.com/e11bio/volara/commit/6adc55a273350ee0b1d02c42181fef88c6f04f5b"
        },
        "date": 1794424318211,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1039.68,
            "range": "± 35.136",
            "unit": "ms",
            "extra": "interpreter startup 16.1 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 35.926,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "96081936afc8ee6fadc09baaea3ccab9207f018a",
          "message": "Deploy docs on version tags and by hand only (#101)\n\nThe docs workflow now runs on a v* tag push and on workflow_dispatch, and\nnot on every push or pull request commit. A tag or a manual run on main\ndeploys; a manual run on any other branch builds without deploying, which\nis how a pull request's docs are checked once it is ready to merge.\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-11T19:04:21Z",
          "url": "https://github.com/e11bio/volara/commit/96081936afc8ee6fadc09baaea3ccab9207f018a"
        },
        "date": 1794424394683,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1494.298,
            "range": "± 21.533",
            "unit": "ms",
            "extra": "interpreter startup 23.5 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 51.401,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Will",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "Will",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "id": "f7cbcdd6552d7dc8dded9dc23a855f1563fafd19",
          "message": "Bump version to 2.1.1\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-11T19:08:59Z",
          "url": "https://github.com/e11bio/volara/commit/f7cbcdd6552d7dc8dded9dc23a855f1563fafd19"
        },
        "date": 1794424631663,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1380.76,
            "range": "± 11.682",
            "unit": "ms",
            "extra": "interpreter startup 21.4 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 47.88,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Will",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "Will",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "id": "83b6617f0777a9ca3bcf99e809f8cf7a106f0caf",
          "message": "Bump version to 2.1.2\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-12T17:19:22Z",
          "url": "https://github.com/e11bio/volara/commit/83b6617f0777a9ca3bcf99e809f8cf7a106f0caf"
        },
        "date": 1794504815112,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1549.461,
            "range": "± 20.606",
            "unit": "ms",
            "extra": "interpreter startup 23.8 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 52.7,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Will",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "Will",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "id": "31f0492835d24a75fab96868c79c9866f3494ad8",
          "message": "Exclude only the broken cloud-volume releases\n\ncloud-volume 12.16.2 makes crackle-codec a required dependency, which\nfixes the import failure in 12.16.0 and 12.16.1\n(seung-lab/cloud-volume#715). Replace the <12.16 cap with exclusions for\nthose two versions.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-12T17:37:11Z",
          "url": "https://github.com/e11bio/volara/commit/31f0492835d24a75fab96868c79c9866f3494ad8"
        },
        "date": 1794505519916,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1395.214,
            "range": "± 44.571",
            "unit": "ms",
            "extra": "interpreter startup 20.5 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 58.727,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "bff3018756128bbcdfe2df99d85086208465efe3",
          "message": "Make Sphinx warnings fatal and fix the docs warnings (#103)\n\nBuild the docs with -W --keep-going and remove the 74 warnings the build\nhad: stop registering .py as a notebook format (conf.py and the example\nscripts were parsed and executed as notebooks), restore the CLI reference\nunder Sphinx 9, and fix the remaining docstring, autodoc and tutorial\nwarnings. Document the docs build in the README.\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-13T19:01:36Z",
          "url": "https://github.com/e11bio/volara/commit/bff3018756128bbcdfe2df99d85086208465efe3"
        },
        "date": 1794596853137,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1506.945,
            "range": "± 29.968",
            "unit": "ms",
            "extra": "interpreter startup 22.7 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 51.36,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "6049803ffeca68ebcd0c1d9ac962bb9eb6c15f30",
          "message": "docs: show stderr of the tutorial's data-download cell (#104)\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-13T19:39:46Z",
          "url": "https://github.com/e11bio/volara/commit/6049803ffeca68ebcd0c1d9ac962bb9eb6c15f30"
        },
        "date": 1794599128998,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 989.148,
            "range": "± 39.297",
            "unit": "ms",
            "extra": "interpreter startup 14.9 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 36.126,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "59e3b898f3ff03db70f593d180b8bdb80cc2c717",
          "message": "Remove block-level benchmarking; daisy's run report replaces it (#108)\n\n* Remove volara's block-level benchmarking\n\nPer-block timing and resource figures now come from daisy's run report\n(resource_tracking, runs.jsonl under the task's tracking path). Remove\nBenchmarkLogger and partial_order (volara.blockwise.benchmark),\nBlockwiseTask.get_benchmark_logger, BlockwiseTask.benchmark,\nPipeline.benchmark, every benchmark_logger.trace wrapper (the wrapped code\nis kept), examples/benchmarks/benchmark_cremi.py and tests/test_benchmark.py.\nThe per-commit CI trend tracking (benchmarks/run.py, the benchmark\nworkflow, docs/source/benchmarks.md) is unchanged.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* Remove the spoof methods, whose only caller was benchmark()\n\nBlockwiseTask.spoof, Dataset.spoof, DB.spoof, SQLite.spoof and\nPostgreSQL.spoof built the throwaway copies that benchmark() ran against.\nNothing else in volara calls them.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* Drop polars and psutil, unused since the benchmarking removal\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude <noreply@anthropic.com>",
          "timestamp": "2026-11-18T19:18:30Z",
          "url": "https://github.com/e11bio/volara/commit/59e3b898f3ff03db70f593d180b8bdb80cc2c717"
        },
        "date": 1795030015170,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1470.089,
            "range": "± 17.263",
            "unit": "ms",
            "extra": "interpreter startup 24.8 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 51.05,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "b4845b82abbf21b95b9b196201fe27fc0adb5374",
          "message": "Add a CSR graph database (#110)\n\n* Add a CSR graph database\n\nvolara.dbs.CSR opens funlib.persistence's CSRGraphDataBase: a graph in\nmemory-mapped arrays under a directory. Its writes become readable when a\ntask ends, so extract-frags and aff-agglom write to it through their bulk\npath whatever bulk_write says (DB.bulk_only). The tasks that take a\ndatabase accept it beside PostgreSQL and SQLite.\n\nNeeds a funlib.persistence with CSRGraphDataBase.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* Resolve funlib.persistence from its CSR branch until it is released\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* CSR: workers enter bulk mode on the handle their blocks write with\n\nA worker's blocks wrote through one handle while another was put in bulk\nmode, so every block rebuilt the arrays. The arrays are now rebuilt once,\nwhen the task ends.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* Require funlib.persistence 0.9.0, which has CSRGraphDataBase\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* Bump version to 2.1.3\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* CSR: no spoof, which the other databases no longer have\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-18T19:33:30Z",
          "url": "https://github.com/e11bio/volara/commit/b4845b82abbf21b95b9b196201fe27fc0adb5374"
        },
        "date": 1795030886112,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1640.317,
            "range": "± 37.787",
            "unit": "ms",
            "extra": "interpreter startup 24.5 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 57.19,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "b43daba55245341c11f393172ad2c12447b81bd5",
          "message": "Raise the pytest-cov floor to 7.0 (#112)\n\npytest-cov below 7.0 fails to combine coverage data with coverage 7.17.5:\nworker processes record statement coverage while the main process records\nbranch coverage. The lowest-direct test leg installs the floor, so it\nfailed after every test passed.\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-25T17:13:31Z",
          "url": "https://github.com/e11bio/volara/commit/b43daba55245341c11f393172ad2c12447b81bd5"
        },
        "date": 1795627212344,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1322.635,
            "range": "± 56.662",
            "unit": "ms",
            "extra": "interpreter startup 19.7 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 52.634,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "93a59056185b2e94598a441364406c4e730da192",
          "message": "Score graph edges from node vectors, and cluster CSR graphs as arrays (#111)\n\n* Score graph edges from node vectors; cluster CSR graphs as arrays\n\nEdgeSimilarity scores the stored edges of a graph by the cosine of its\nnodes' vectors, reading the graph alone, and writes the scored edges to a\nsecond database for GraphMWS. The vectors live in NodeArrays, a directory\nof npy files keyed by node id.\n\nGraphMWS reads a CSR database as arrays and clusters with\nmwatershed.cluster_arrays (mwatershed >= 0.6.0), unless mean_attrs asks\nfor segment attributes.\n\nCSR.open in a read mode no longer requires volara's default attributes,\nso a store written without them opens.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* EdgeSimilarity: a block of empty space inside the graph holds nothing\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* Require funlib.persistence 0.9.1 and read empty blocks directly\n\n0.9.1 returns the empty graph for a region of empty cells inside a CSR\ngraph, so EdgeSimilarity no longer catches the reshape error.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* Use funlib.persistence 0.9.2 for node vectors, block reads and edge selection\n\nfunlib.persistence 0.9.2 provides what this branch carried itself.\n\n- Remove volara.node_arrays (NodeArrays, its writer and reader). Vectors\n  are a node attribute of the graph: stored in it, or kept beside it in a\n  directory of extra fields. CSR gains `extra_fields`, passed to\n  CSRGraphDataBase.\n- EdgeSimilarity reads a block with CSRGraphDataBase.read_block (the block,\n  the far ends of its edges and their vectors in one read) and drops the\n  `vectors` field. Its source `db` is a CSR graph; the conversion of SQL\n  rows to arrays is removed. `out_db` is any database, as before.\n- GraphMWS reads arrays with edge_ends=\"u\", the rule of read_graph, so the\n  array path and the networkx path cluster the same edges for a roi that\n  edges cross. The far ends of such edges are looked up in the starting\n  LUT, as the networkx path does.\n- GraphMWS compares starting LUT ids as uint64; int64 against uint64 went\n  through float64 and raised for ids above 2**53 that the LUT holds.\n- The EdgeSimilarity log no longer calls a zero or non-finite vector a\n  missing one.\n- Tests build bare CSR graphs with CSRGraphDataBase.from_arrays; new tests\n  for a roi that edges cross, for the array path having run, for worker\n  processes, and for extra fields through the CSR descriptor.\n- Require funlib.persistence>=0.9.2 and relock.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-30T19:52:29Z",
          "url": "https://github.com/e11bio/volara/commit/93a59056185b2e94598a441364406c4e730da192"
        },
        "date": 1796068862109,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 934.39,
            "range": "± 32.766",
            "unit": "ms",
            "extra": "interpreter startup 15.2 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 43.109,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "a22220f1e1854ab8392633755364b07d8a14aef7",
          "message": "Bump version to 2.2.0 (#113)\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-11-30T20:57:00Z",
          "url": "https://github.com/e11bio/volara/commit/a22220f1e1854ab8392633755364b07d8a14aef7"
        },
        "date": 1796072628988,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1271.51,
            "range": "± 29.351",
            "unit": "ms",
            "extra": "interpreter startup 18.6 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 55.939,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "Jeff Rhoades",
            "username": "rhoadesScholar",
            "email": "37990507+rhoadesScholar@users.noreply.github.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "e7bbe8a9fcb1e2b761c57d407b0a285b341f97d8",
          "message": "AffAgglom: configurable edge reduction (mean, min, median, max) (#115)\n\n* AffAgglom: configurable edge reduction (mean, min, median, max)\n\nAdds AffAgglom.reduction, default \"mean\" (unchanged behaviour up to\nfloating-point rounding). Each score reduces the affinities over the boundary\nvoxels of all its offsets, pooled. The brute-force test now covers every\nreduction.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* AffAgglom: faster min/max/median, no integer overflow in median\n\nmin and max reduce with np.minimum.at / np.maximum.at instead of a sort,\nand the median sorts by affinity then stably by pairing rather than with\nnp.lexsort, which sorts both keys stably. On a 128^3 block with 10^4\nfragments and 11 offsets this brings min and max down to about the time\nof the mean, and the median about 10% faster than before.\n\nThe two middle values of an even-count median are halved before they are\nadded, so integer affinities other than uint8 (which is converted to\nfloat32 earlier) cannot wrap around. Also fixes a stale comment that still\nnamed count_affs.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n* AffAgglom: reduce mean, min and max per offset; median propagates NaN\n\nOnly the median needs all of a score's boundary affinities at once. The\nmean, min and max now reduce each offset's boundary on its own, holding\none offset at a time, and combine the per-pair results across a score's\noffsets, so the default path's peak memory no longer grows with the\nnumber of offsets. The mean is again the count-weighted mean of the\noffsets' means, summed in offset order as the builtin sum does, so its\nscores match 2.2.0's.\n\nThe median of a pair with a NaN affinity is now NaN, as numpy.median\nand the other three reductions take it, rather than the middle of the\nvalues with NaN sorted last.\n\nTests: a NaN case for every reduction, a tracemalloc check that the mean,\nmin and max peak no higher over eight offsets than over one, and the\npooled-offsets case kept for the median only. The reduction docstring\nnotes that a rerun with a new setting needs a new output.\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude <noreply@anthropic.com>",
          "timestamp": "2026-12-09T16:38:22Z",
          "url": "https://github.com/e11bio/volara/commit/e7bbe8a9fcb1e2b761c57d407b0a285b341f97d8"
        },
        "date": 1796834706038,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1278.764,
            "range": "± 28.633",
            "unit": "ms",
            "extra": "interpreter startup 19.0 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 59.807,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "d673e09b33eca108f9a059d2ff26b15fedbb7ba0",
          "message": "Bump version to 2.3.0 (#117)\n\n2.3.0 adds AffAgglom's `reduction` field (mean, min, median or max), with\nthe default mean unchanged from 2.2.0. The API reference documents the field\nfrom its docstring, so no other file states the version or needs an entry.\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-12-09T17:01:14Z",
          "url": "https://github.com/e11bio/volara/commit/d673e09b33eca108f9a059d2ff26b15fedbb7ba0"
        },
        "date": 1796836123655,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1374.361,
            "range": "± 28.505",
            "unit": "ms",
            "extra": "interpreter startup 19.5 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 54.223,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "8b2c6fb6ad8a5d0728be037f97d67c0757cfdf9e",
          "message": "BlockwiseTask.uses_gpu: ask daisy to measure the GPU per block (#120)\n\nA task whose workers compute on a GPU sets uses_gpu=True; it is handed to\ndaisy.Task next to resource_tracking, and daisy then records each block's\npeak GPU memory and mean utilisation from NVML inside the worker. Off by\ndefault, so no other task touches NVML. The flag is no part of task_name:\nchanging it keeps the completed blocks and the outputs.\n\nNeeds daisy 2.0.3, which added Task(uses_gpu=...); the floor and the lock\nmove to it.\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-12-09T20:31:30Z",
          "url": "https://github.com/e11bio/volara/commit/8b2c6fb6ad8a5d0728be037f97d67c0757cfdf9e"
        },
        "date": 1796848879501,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1123.756,
            "range": "± 38.083",
            "unit": "ms",
            "extra": "interpreter startup 15.5 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 48.744,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "8e41b916834b0150eb96ef7535b82b5469656867",
          "message": "ExtractFrags: a weight per affinity offset, so long range offsets can be split-only (#122)\n\n* ExtractFrags: a weight per affinity offset, so long range offsets can be split-only\n\nAn edge enters the mutex watershed as weight * affinity + bias. With a weight\nof 1, a bias of -0.9 leaves every affinity above 0.9 positive, and a positive\nlong range edge joins voxels with nothing connecting them in between. Those\nfragments are not in one piece, and the pieces become fragments of their own\nwhen a block is relabelled by connected component, after the debris filter.\nA weight equal to the negative of the bias keeps the offset at or below zero.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* ExtractFrags.weights: validate against the neighborhood; state when split-only holds\n\n- The validator compared `weights` with `bias`. A one-value bias is\n  broadcast over the offsets, so a one-value `weights` passed and the\n  affinities of every other offset were left out of the edges without an\n  error. `weights` now needs one value per offset of the neighborhood.\n- The docstring promised a split-only offset for a weight equal to the\n  negative of the bias. That holds only with `noise_eps` and `sigma`\n  unset: both are added unscaled. The docstring says so.\n- The control test and the split-only test are one parametrized test.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-12-16T15:13:31Z",
          "url": "https://github.com/e11bio/volara/commit/8e41b916834b0150eb96ef7535b82b5469656867"
        },
        "date": 1797434668971,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1474.702,
            "range": "± 19.711",
            "unit": "ms",
            "extra": "interpreter startup 22.6 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 62.576,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "f0566d3361112a2bea08526e61b80bf86bea18bf",
          "message": "Tasks declare the artifacts they write; every artifact reports its stored bytes (#118)\n\n* Tasks declare the artifacts they write; descriptors report stored bytes\n\nA graph descriptor can name a part of itself (nodes, edges, one node\nattribute, one edge attribute). Every BlockwiseTask reports its artifacts:\nwhole arrays, look up tables and, for graphs, the parts it writes.\ndrop_artifacts is derived from that list, and every artifact reports the\nbytes stored under its paths now, through the fsspec filesystem of each\npath. A part of an SQL database has no file of its own and reports None.\n\nPart of #116.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* Test the PostgreSQL descriptor's paths and bytes without a server\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* TEMPORARY, REMOVE BEFORE MERGE: pin funlib.persistence to unreleased PR #62\n\nvolara now needs the graph-parts calls of funlib.persistence\n(funkelab/funlib.persistence#62: drop_edges, drop_node_attr, drop_edge_attr,\npart_paths, pending_paths, SQLiteGraphDataBase.paths). They are merged there\nand in no release yet, so [tool.uv.sources] pins the commit and uv.lock\nfollows it.\n\nBefore this branch can merge: remove the [tool.uv.sources] table, set the\nfunlib.persistence floor in [project.dependencies] to the release that\ncontains #62, and run uv lock.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* Graph parts have one owner each, on funlib.persistence's parts API\n\nEvery file of a stored graph belongs to exactly one part: `nodes` is the\nids and positions, `edges` the adjacency, and every other node or edge\nattribute is a part of its own, by name. `db.nodes()` and `db.edges()` no\nlonger take attributes; `db.node_parts()` and `db.edge_parts()` return the\nlist of parts a task that creates nodes or edges writes.\n\nvolara's copy of the CSR layout is gone (`CSR._arrays`, `CSR._part_paths`,\nreading `meta.json`, the name of the SQLite metadata file). Paths come from\n`CSRGraphDataBase.part_paths()`, `pending_paths()` and\n`SQLiteGraphDataBase.paths()`; drops call the public `drop_edges()`,\n`drop_node_attr()` and `drop_edge_attr()`, and PostgreSQL is emptied by\nopening it with mode \"w\". No private funlib.persistence graph name is used.\n\nDropping one attribute is now implemented on every backend, so the\n`NotImplementedError` and the `rmtree` of an extra directory are removed.\n\nEach task reports exactly the parts it writes, so no part has two owners\nand per-task bytes sum to what is stored. The task that creates the nodes\nowns every declared node attribute, the task that creates the edges every\ndeclared edge attribute, written or not. `AffAgglom` and `DistanceAgglom`\ngain `existing_edges` (own only the attributes written; dropping the task\nleaves the edges) and `other_edge_attrs` (attributes another task owns),\nfor two tasks that write edges into one graph. Neither changes what a task\ncomputes or invalidates stored output.\n\nBehaviour changes against 2.3.0: `PostgreSQL.drop()` leaves an empty\ndatabase with its metadata, where it left tables without metadata;\n`SQLite.drop()` also removes the side files SQLite keeps beside the\ndatabase.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* Remove the temporary funlib.persistence pin; floor is 0.10.0\n\nfunlib.persistence 0.10.0 is released and contains the graph-parts calls\nthis branch uses. The [tool.uv.sources] git pin is removed, the floor is\nfunlib.persistence>=0.10.0, and uv.lock takes 0.10.0 from PyPI. Nothing\nelse moved in the lock.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* One edge-writing task per graph: remove existing_edges and other_edge_attrs\n\nThe maintainer's decision: an edge task owns the edges it creates and every\nedge attribute the graph declares, and dropping it drops the edges, as in\n2.3.0. `AffAgglom` and `DistanceAgglom` lose the two fields that let a\nsecond edge-writing task own only its attributes.\n\nTwo edge-writing tasks on one graph both report its edges, so their bytes\noverlap and dropping either drops the edges of both. That is a known limit,\nstated in the docs of `artifacts`; nothing validates or warns about it.\n`Pipeline.artifacts` lists each part once, so a pipeline's total stays\nexact, which the end-to-end test asserts.\n\nThe part API stays (`node_attr`, `edge_attr`, attribute drops on every\nbackend, `node_parts`, `edge_parts`), tested at the descriptor level.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n* Artifacts: review fixes for SQLite drop, legacy tasks, totals and undeclared attributes\n\n- SQLite.paths, bytes and drop list the files of the database as it is\n  stored, without passing the descriptor's attributes. A descriptor whose\n  attributes differ from the stored ones could not measure or drop the\n  database: opening it raised AssertionError and nothing was removed.\n- BlockwiseTask.artifacts defaults to output_datasets for a task class\n  that overrides output_datasets and not artifacts, so a task written\n  before artifacts existed (Predict in volara-ml, for one) is not\n  reported as writing nothing.\n- volara.artifacts.total_bytes sums the bytes of artifacts and returns\n  None when one of them cannot be measured. The documented\n  sum(a.bytes ...) raised TypeError for a task writing into an SQL graph;\n  the docstrings now name total_bytes and state that an unmeasurable\n  artifact has bytes of None.\n- Dropping an attribute the stored graph does not declare is a no-op on\n  every backend. It raised ValueError on SQL and was a no-op on CSR; the\n  Artifact protocol says nothing stored is a no-op.\n\nCo-Authored-By: Claude Fable 5.2 <noreply@anthropic.com>\n\n---------\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-12-16T15:12:40Z",
          "url": "https://github.com/e11bio/volara/commit/f0566d3361112a2bea08526e61b80bf86bea18bf"
        },
        "date": 1797434703423,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1476.726,
            "range": "± 11.998",
            "unit": "ms",
            "extra": "interpreter startup 23.0 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 63.469,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      },
      {
        "commit": {
          "author": {
            "name": "William Patton",
            "username": "pattonw",
            "email": "wllmpttn24@gmail.com"
          },
          "committer": {
            "name": "GitHub",
            "username": "web-flow",
            "email": "noreply@github.com"
          },
          "id": "727ecda74e62d3ed2ebee5010695d6a184541241",
          "message": "Bump version to 2.4.0 (#123)\n\n2.4.0 adds task artifacts with stored bytes (#118), BlockwiseTask.uses_gpu\n(#120) and ExtractFrags.weights (#122). The package version is read from\n`volara.__version__`; no other file states it and uv.lock does not record it.\n\nCo-authored-by: Claude Fable 5.2 <noreply@anthropic.com>",
          "timestamp": "2026-12-16T15:48:05Z",
          "url": "https://github.com/e11bio/volara/commit/727ecda74e62d3ed2ebee5010695d6a184541241"
        },
        "date": 1797436534353,
        "tool": "customSmallerIsBetter",
        "benches": [
          {
            "name": "import volara.blockwise, volara.datasets (cold)",
            "value": 1461.848,
            "range": "± 8.418",
            "unit": "ms",
            "extra": "interpreter startup 22.6 ms subtracted; n=10"
          },
          {
            "name": "pytest wall time",
            "value": 62.882,
            "unit": "s",
            "extra": "`uv run pytest --cov-report=xml` in the tests job"
          }
        ]
      }
    ]
  }
}