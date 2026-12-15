# Ordered split manifests

`isic2017_split.csv` and `isic2018_split.csv` are the ordered image-ID manifests actually used in the reported experiments: header `split,image_id`, rows ordered train -> val -> test, produced from sorted filename order by `prepare_isic.py`.

Reconstruct the data arrays with:

    python prepare_isic.py --dataset ISIC2017 --images <images> --masks <masks> --split-manifest splits/isic2017_split.csv --output datasets/isic2017

`ph2_ids.txt` lists the 200 PH2 images; all are used as test, in sorted filename order.
