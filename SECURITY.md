# Security

Report a security issue privately using the repository's GitHub security advisory channel when available. Include the affected version, operating system and the smallest non-sensitive input needed to describe the problem. Use immutable local safetensors for untrusted weight analysis. Keep cache directories private and dependency versions updated.

MergeLens reads checkpoint weights through safetensors. The PyTorch 2.15.0 dependency floor also incorporates upstream fixes for PyTorch checkpoint deserialization, which may matter when running related tools in the same environment. [PyTorch advisory fixed in 2.10.0](https://github.com/pytorch/pytorch/security/advisories/GHSA-63cw-57p8-fm3p) · [PyTorch advisory fixed in 2.15.0](https://github.com/pytorch/pytorch/security/advisories/GHSA-v32g-mr63-3j83)
