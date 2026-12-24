# Third-party notices

## PyXtal: Wyckoff-set table

`materials_ml_primer/wyckoff_sets.json` is derived from `pyxtal/database/wyckoff_sets.json` of PyXtal 1.1.5 (<https://github.com/MaterSim/PyXtal>) by `_build/make_wyckoff_sets.py`, which keeps only the permutations of the Wyckoff letters. PyXtal's table lists, for each space group, the coset representatives of its normalizer and how they map the Wyckoff positions onto each other, as tabulated by the Bilbao Crystallographic Server (program WYCKSETS; M. I. Aroyo et al., *Z. Kristallogr.* **221**, 15 (2006)).

PyXtal is distributed under the following license:

```text
MIT License

Copyright 2018 Scott Fredericks, Qiang Zhu

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## CGCNN: atom feature table and network

`materials_ml_primer/cgcnn_atom_init.json` is the file `data/sample-regression/atom_init.json` of the CGCNN repository (<https://github.com/txie-93/cgcnn>, commit f42ab23), unchanged. The classes `ConvLayer` and `CrystalGraphConvNet` in `materials_ml_primer/cgcnn.py` follow `cgcnn/model.py` of the same commit (same layers and parameter names, with the pooling vectorized), and `crystal_graph` follows the graph construction of `cgcnn/data.py`. The method is described in T. Xie and J. C. Grossman, *Phys. Rev. Lett.* **120**, 145301 (2018).

CGCNN is distributed under the following license:

```text
MIT License

Copyright (c) 2018 Tian Xie

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## JARVIS-DFT: material identifiers and formation energies

The experiments use the JARVIS-DFT 3D data set of the National Institute of Standards and Technology (NIST), downloaded at run time with jarvis-tools (`dft_3d_2021`, snapshot of 2021.8.18, and `dft_3d`, snapshot of 2025.9.24; <https://doi.org/10.6084/m9.figshare.6815699>). The data set itself is not redistributed. `experiments/data_splits/data_splits_results.json` and the page built from it, `web/data_splits.html`, contain the JARVIS identifier, formula and formation energy of 2000 of its materials, rounded to 0.001 eV/atom, next to the predictions of this repository's models.

Source of these values: National Institute of Standards and Technology; K. Choudhary et al., *npj Comput. Mater.* **6**, 173 (2020), <https://doi.org/10.1038/s41524-020-00440-1>. The [catalog entry of JARVIS](https://catalog.data.gov/dataset/jarvis-joint-automated-repository-for-various-integrated-simulations) names the [NIST license](https://www.nist.gov/open/license), under which works of NIST employees are not subject to copyright protection in the United States and NIST asks to be acknowledged as the source. The data are provided "as is", without warranty of any kind.

## Li et al.: R² per held-out element

`_build/build_data_splits.py` and `_build/build_cgcnn.py` quote, for comparison, the per-element R² of XGBoost and ALIGNN read from Supplementary Figures 2 and 3 of K. Li et al., *Commun. Mater.* **6**, 9 (2025), <https://doi.org/10.1038/s43246-024-00731-w> (arXiv:2406.06489), published under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
