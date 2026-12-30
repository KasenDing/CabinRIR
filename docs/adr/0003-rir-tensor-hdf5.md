# ADR-0003 — HDF5 v1 for multi-channel impulse responses

**Status** Accepted

## Context

The CPU and hybrid solvers need a common output that training and calibration
tools can read without installing a solver or CAD backend. Reversing the
excitation direction for an acoustic reciprocity pass can silently swap
channels when the two device counts happen to match.

## Decision

Store one [RIRTensor v1](../specs/rir_tensor.md) per HDF5 file. A root schema
identifier and integer sample rate accompany a dense float32 dataset ordered
by **physical source, physical receiver, time**. A separate scalar UTF-8 JSON
dataset preserves nested configuration snapshots, positions, solver provenance
and optional descriptors, including metadata too large for a small HDF5 attribute.

Require an explicit `direction` of `forward` (excite sources) or `reciprocal`
(excite receivers). The solver adapter must put either result in the same
physical channel order before writing. It must establish that reciprocity is
valid for the transducers and account for directivity. Storage performs no
transpose, resampling, normalization or directivity correction.

## Consequences

Consumers can slice the sample dataset directly and inspect provenance separately.
The reader rejects unknown schema versions. New metadata keys can carry extra
solver settings without changing the channel contract. Round-trip equality
applies to the sample bits and metadata values. HDF5 container bytes may vary
by library version. SOFA export and acoustic simulation remain separate work.
