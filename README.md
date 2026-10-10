# DSE-Based Full-profile Quantitative Phase Analysis

This repository contains the source code accompanying the scientific article
**“Full-profile quantitative XRD analysis of alumina polymorphs and pseudoboehmite using the Debye scattering equation”**.

The project implements tools for atomistic modeling, simulation of diffraction patterns using the Debye scattering equation (DSE), and quantitative X-ray phase analysis.

---

## Example of Quantitative Phase Analysis Result

![Result of quantitative phase analysis for a test sample](image.svg)

*Example of the quantitative phase analysis result for a test sample obtained using the DSE-based full-profile approach.*

---

## Installation

Requires Python 3.10 or newer.

### 1. Clone the repository

```bash
git clone https://github.com/ivan-yu-petrov/DSE_QPA.git
cd DSE_QPA
```

### 2. Create and activate a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### 3. Install dependencies and the package

```bash
pip install -r requirements.txt
pip install -e .
```

`requirements.txt` pins the exact package versions used to obtain the results in the article.
`pip install -e .` installs the `core` package in editable mode, so it can be imported from any directory and changes to the source code take effect without reinstalling.

### 4. Check the installation

```bash
python -c "import core.quantitative_phase_analysis; print('OK')"
```

### Running the scripts

With the virtual environment activated, run the scripts from `src/scripts`, for example:

```bash
python src/scripts/qpa_exp_refs.py
```

---

## Project Structure

All executable and library files of the project are located in the `src` directory.

### `src/core`

This directory contains the core functionality of the project:


1. **Simulation of diffraction patterns using the Debye formula**
   Generation of model diffraction patterns via a linear combination of diffraction patterns calculated for individual particles using the Debye scattering equation.
   - `particle_distribution.py`

2. **Quantitative X-ray phase analysis**
   Implementation of full-profile quantitative phase analysis based on calculated diffraction patterns.
   - `quantitative_phase_analysis.py`

---

### `src/scripts`

This directory contains high-level scripts for model generation and quantitative analysis:


- **Quantitative phase analysis**
  - `qpa_exp_refs.py` — quantitative phase analysis using experimental reference patterns
  - `qpa_dse_refs.py` — quantitative phase analysis using DSE-calculated reference patterns

---

## Notes

The code is intended for research use and is closely aligned with the methodology described in the accompanying publication.
Users are encouraged to consult the article for theoretical background and detailed explanation of the implemented approaches.

---

## Contact

**Ivan Petrov**  
PhD student  
Department of Physical Methods for Solid Research  
Novosibirsk State University

*   **Primary Email:** [ivan.yu.petrov@gmail.com](mailto:ivan.yu.petrov@gmail.com)
*   **Academic Email:** [i.petrov2@g.nsu.ru](mailto:i.petrov2@g.nsu.ru)

---

### Professional Profiles & Links

*   **[Google Scholar](https://scholar.google.com/citations?user=-cOHl1EAAAAJ&hl=en)** 
*   **[ORCID](https://orcid.org/0000-0002-7968-1130)**


