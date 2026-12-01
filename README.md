# ThermaFusion

ThermaFusion classifies paired RGB and thermal object crops from PST900. Separate MobileNetV3-Small classifiers feed a weighted fusion rule based on sensor quality and predictive uncertainty. The thermal classifier also uses Haar detail features.

## Install and predict

Use Python 3.11 or 3.12. The first prediction downloads pretrained MobileNet weights. For prediction, supply matching crops of the same object or omit one sensor.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v test_numerics
python predict_refined.py checkpoints/refined.pt --rgb rgb_crop.png --thermal thermal_crop.png
```

## Demo

The included PST900 demo subset provides 27 selectable object crops from 12 RGB–thermal frame pairs. Run these commands from the project folder after installing the main requirements.

```bash
python -m pip install -r requirements-demo.txt
python -m streamlit run demo.py
```

The first launch downloads pretrained MobileNet weights. The included checkpoint is ready for inference.

## Results

On 481 official test crops, refined fusion achieved 0.944 macro-F1 under strong simulated thermal noise versus 0.907 for equal weights. Under strong RGB defocus it achieved 0.680 versus 0.774. Haar improved clean thermal classification and hurt it under stripe noise. Crop locations come from ground-truth masks.

See the [refined results](artifacts/refined), and the [original benchmark](benchmark.csv).

## References

- **PST900 dataset** — Shivakumar et al., [PST900: RGB-Thermal Calibration, Dataset and Segmentation Network](https://arxiv.org/abs/1909.10980), ICRA 2020.
- **MobileNetV3-Small** — Howard et al., [Searching for MobileNetV3](https://openaccess.thecvf.com/content_ICCV_2019/html/Howard_Searching_for_MobileNetV3_ICCV_2019_paper.html), ICCV 2019.
- **Haar wavelet features** — Mallat, [A Theory for Multiresolution Signal Decomposition: The Wavelet Representation](https://doi.org/10.1109/34.192463), IEEE TPAMI, 1989.
- **Monte Carlo dropout** — Gal and Ghahramani, [Dropout as a Bayesian Approximation: Representing Model Uncertainty in Deep Learning](https://proceedings.mlr.press/v48/gal16.html), ICML 2016.
