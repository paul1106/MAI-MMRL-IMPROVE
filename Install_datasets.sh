#!/bin/bash
###############################################
# CONFIG
###############################################
DATA=/project/aimm/cboru1106/datasets
mkdir -p $DATA
echo "[INFO] Dataset root: $DATA"

extract_auto () {
    FILE=$1
    DIR=$2
    echo "[INFO] Extracting $FILE ..."
    if [[ $FILE == *.zip ]]; then
        unzip -q "$FILE" -d "$DIR"
    else
        tar -xzf "$FILE" -C "$DIR"
    fi
}

###############################################
# 1. Caltech101
###############################################
echo "[INFO] Installing Caltech101..."
mkdir -p $DATA/caltech-101
cd $DATA/caltech-101

wget -q "https://data.caltech.edu/records/mzrjq-6wc02/files/caltech-101.zip?download=1" -O caltech101.zip
extract_auto caltech101.zip $DATA/caltech-101

# 解出真正的 tar.gz
if [ -f "$DATA/caltech-101/caltech-101/101_ObjectCategories.tar.gz" ]; then
    mv caltech-101/101_ObjectCategories.tar.gz .
fi

tar -xzf 101_ObjectCategories.tar.gz
rm -rf caltech-101

wget -q "https://drive.usercontent.google.com/download?id=1hyarUivQE36mY6jSomru6Fjd-JzwcCzN" \
    -O split_zhou_Caltech101.json


###############################################
# 2. Oxford Pets
###############################################
echo "[INFO] Installing Oxford Pets..."
mkdir -p $DATA/oxford_pets
cd $DATA/oxford_pets

wget -q https://www.robots.ox.ac.uk/~vgg/data/pets/data/images.tar.gz
wget -q https://www.robots.ox.ac.uk/~vgg/data/pets/data/annotations.tar.gz

tar -xzf images.tar.gz
tar -xzf annotations.tar.gz

wget -q "https://drive.usercontent.google.com/download?id=1501r8Ber4nNKvmlFVQZ8SeUHTcdTTEqs" \
    -O split_zhou_OxfordPets.json


###############################################
# 3. Flowers102
###############################################
echo "[INFO] Installing Oxford Flowers..."
mkdir -p $DATA/oxford_flowers
cd $DATA/oxford_flowers

wget -q https://www.robots.ox.ac.uk/~vgg/data/flowers/102/102flowers.tgz
tar -xzf 102flowers.tgz

wget -q https://www.robots.ox.ac.uk/~vgg/data/flowers/102/imagelabels.mat
wget -q "https://drive.usercontent.google.com/download?id=1AkcxCXeK_RCGCEC_GvmWxjcjaNhu-at0" -O cat_to_name.json
wget -q "https://drive.usercontent.google.com/download?id=1Pp0sRXzZFZq15zVOzKjKBu4A9i01nozT" -O split_zhou_OxfordFlowers.json


###############################################
# 4. Food-101
###############################################
echo "[INFO] Installing Food101..."
mkdir -p $DATA/food-101
cd $DATA/food-101

wget -q http://data.vision.ee.ethz.ch/cvl/food-101.tar.gz
tar -xzf food-101.tar.gz

wget -q "https://drive.usercontent.google.com/download?id=1QK0tGi096I0Ba6kggatX1ee6dJFIcEJl" \
    -O split_zhou_Food101.json


###############################################
# 5. DTD dataset
###############################################
echo "[INFO] Installing DTD..."
cd $DATA

wget -q https://www.robots.ox.ac.uk/~vgg/data/dtd/download/dtd-r1.0.1.tar.gz -O dtd.tar.gz
tar -xzf dtd.tar.gz
mv dtd-r1.0.1 dtd

wget -q "https://drive.usercontent.google.com/download?id=1u3_QfB467jqHgNXC00UIzbLZRQCg2S7x" \
    -O dtd/split_zhou_DescribableTextures.json


###############################################
# 6. EuroSAT
###############################################
echo "[INFO] Installing EuroSAT..."
mkdir -p $DATA/eurosat
cd $DATA/eurosat

wget -q http://madm.dfki.de/files/sentinel/EuroSAT.zip -O EuroSAT.zip
unzip -q EuroSAT.zip

wget -q "https://drive.usercontent.google.com/download?id=1Ip7yaCWFi0eaOFUGga0lUdVi_DDQth1o" \
    -O split_zhou_EuroSAT.json


###############################################
# 7. FGVC Aircraft
###############################################
echo "[INFO] Installing FGVC Aircraft..."
mkdir -p $DATA/fgvc_aircraft
cd $DATA/fgvc_aircraft

wget -q https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/archives/fgvc-aircraft-2013b.tar.gz
tar -xzf fgvc-aircraft-2013b.tar.gz

mv fgvc-aircraft-2013b/data/* .
rm -rf fgvc-aircraft-2013b


###############################################
# 8. SUN397
###############################################
echo "[INFO] Installing SUN397..."
mkdir -p $DATA/sun397
cd $DATA/sun397

wget -q http://vision.princeton.edu/projects/2010/SUN/SUN397.tar.gz
tar -xzf SUN397.tar.gz

wget -q https://vision.princeton.edu/projects/2010/SUN/download/Partitions.zip
unzip -q Partitions.zip

wget -q "https://drive.usercontent.google.com/download?id=1y2RD81BYuiyvebdN-JymPfyWYcd8_MUq" \
    -O split_zhou_SUN397.json


###############################################
# 9. Stanford Cars
###############################################
echo "[INFO] Installing Stanford Cars..."
mkdir -p $DATA/stanford_cars
cd $DATA/stanford_cars

wget -q http://ai.stanford.edu/~jkrause/car196/cars_train.tgz
wget -q http://ai.stanford.edu/~jkrause/car196/cars_test.tgz
wget -q https://ai.stanford.edu/~jkrause/cars/car_devkit.tgz -O devkit.tgz
wget -q http://ai.stanford.edu/~jkrause/car196/cars_test_annos_withlabels.mat

tar -xzf cars_train.tgz
tar -xzf cars_test.tgz
tar -xzf devkit.tgz

wget -q "https://drive.usercontent.google.com/download?id=1ObCFbaAgVu0I-k_Au-gIUcefirdAuizT" \
    -O split_zhou_StanfordCars.json


###############################################
# 10. UCF101
###############################################
echo "[INFO] Installing UCF101..."
mkdir -p $DATA/ucf101
cd $DATA/ucf101

wget -q "https://drive.usercontent.google.com/download?id=10Jqome3vtUA2keJkNanAiFpgbyC9Hc2O" \
    -O UCF-101-midframes.zip
unzip -q UCF-101-midframes.zip

wget -q "https://drive.usercontent.google.com/download?id=1I0S0q91hJfsV9Gf4xDIjgDq4AqBNJb1y" \
    -O split_zhou_UCF101.json


###############################################
# 11. ImageNet — manual installation
###############################################
echo "[WARNING] ImageNet must be uploaded manually to:"
echo "         $DATA/imagenet/images/train"
echo "         $DATA/imagenet/images/val"
mkdir -p $DATA/imagenet


###############################################
# 12. ImageNetV2
###############################################
echo "[INFO] Installing ImageNetV2..."
mkdir -p $DATA/imagenetv2
cd $DATA/imagenetv2

wget -q https://s3-us-west-2.amazonaws.com/imagenetv2public/imagenetv2-matched-frequency.tar.gz
tar -xzf imagenetv2-matched-frequency.tar.gz

# copy classnames.txt if exists
if [ -f "$DATA/imagenet/classnames.txt" ]; then
    cp $DATA/imagenet/classnames.txt .
fi


###############################################
# 13. ImageNet-Sketch
###############################################
echo "[INFO] Installing ImageNet-Sketch..."
mkdir -p $DATA/imagenet-sketch
cd $DATA/imagenet-sketch

wget -q https://github.com/HaohanWang/ImageNet-Sketch/archive/refs/heads/master.zip -O sketch.zip
unzip -q sketch.zip
mv ImageNet-Sketch-master/* .

if [ -f "$DATA/imagenet/classnames.txt" ]; then
    cp $DATA/imagenet/classnames.txt .
fi


###############################################
# 14. ImageNet-A
###############################################
echo "[INFO] Installing ImageNet-A..."
mkdir -p $DATA/imagenet-adversarial
cd $DATA/imagenet-adversarial

wget -q https://github.com/hendrycks/natural-adv-examples/archive/refs/heads/master.zip -O ina.zip
unzip -q ina.zip
mv natural-adv-examples-master/imagenet-a .

if [ -f "$DATA/imagenet/classnames.txt" ]; then
    cp $DATA/imagenet/classnames.txt .
fi


###############################################
# 15. ImageNet-R
###############################################
echo "[INFO] Installing ImageNet-R..."
mkdir -p $DATA/imagenet-rendition
cd $DATA/imagenet-rendition

wget -q https://github.com/hendrycks/imagenet-r/archive/refs/heads/master.zip -O inr.zip
unzip -q inr.zip
mv imagenet-r-master/imagenet-r .

if [ -f "$DATA/imagenet/classnames.txt" ]; then
    cp $DATA/imagenet/classnames.txt .
fi

echo "============================================"
echo "[DONE] ALL DATASETS INSTALLED SUCCESSFULLY!"
echo "============================================"
