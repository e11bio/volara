.. _sec_api:

API Reference
=============

.. automodule:: volara
    :no-index:


.. contents::
   :local:
   :depth: 2

Databases
=========

.. automodule:: volara.dbs
    :members:

Artifacts
=========

.. automodule:: volara.artifacts
    :members:

Look up tables
==============

.. autopydantic_model:: volara.lut.LUT
    :members:

Datasets
========

.. automodule:: volara.datasets
    :members:
    :exclude-members: Field

Dataset Operations
==================

.. automodule:: volara.ops
    :members:

Blockwise Tasks
===============

.. currentmodule:: volara.blockwise

.. autofunction:: get_task

.. autopydantic_model:: BlockwiseTask
    :members:

.. autopydantic_model:: AffAgglom
    :members:

.. autopydantic_model:: ApplyShift
    :members:

.. autopydantic_model:: Argmax
    :members:

.. autopydantic_model:: ComputeShift
    :members:

.. autopydantic_model:: DistanceAgglom
    :members:

.. autopydantic_model:: EdgeSimilarity
    :members:

.. autopydantic_model:: ExtractFrags
    :members:

.. autopydantic_model:: GraphMWS
    :members:

.. autopydantic_model:: Relabel
    :members:

.. autopydantic_model:: SeededExtractFrags
    :members:

.. autopydantic_model:: Threshold
    :members:

