# Creative Birds: Self-Supervised Single-View 3D Style Transfer

Official code for the ICCV 2023 paper by Renke Wang\*, Guimin Que\*, Shuo Chen, Xiang Li, Jun Li and Jian Yang (\* equal contribution).

[Paper](https://arxiv.org/abs/2307.14127) | [Homepage](https://wrk226.github.io)

## Visualizations
- Evolutionary Birds from Different Angles
![rot](https://user-images.githubusercontent.com/111099396/185560433-c4e86a75-708c-4f3d-89ea-15058945bab1.gif)
- Shape transfer with Different Scale Factor (Alpha)
![alpha](https://user-images.githubusercontent.com/111099396/185732041-8fd439e9-62cf-49b5-a7f4-65860762dd10.gif)
- Texture transfer with Different Switch Gate
![tex](https://user-images.githubusercontent.com/111099396/185732037-f539f30e-58db-49c7-a5d5-cbd2dc5a2bdd.gif)


## Prerequisites
- Download code & pre-trained model:
Git clone the code by:
```
git clone https://github.com/wrk226/creative_birds $ROOTPATH
```
The pretrained model can be found from [here](https://drive.google.com/file/d/1Agf_G9OaCvXPoenRK5vpj3VckuFPGRMg/view?usp=sharing), which should be unzipped in `$ROOTPATH`.
- Install packages:
```
conda create -n evo_trans python=3.6
conda activate evo_trans
conda install pytorch==1.8.0 torchvision==0.9.0 cudatoolkit=11.1 -c pytorch -c conda-forge
pip install -r requirements.txt
```

- Install external tools:

```
cd $ROOTPATH/dependency
unzip meshzoo-0.4.3.zip
cd meshzoo-0.4.3
python setup.py install
```

```
cd $ROOTPATH/dependency
unzip neural_renderer.zip
cd neural_renderer
python setup.py install
```

## Run the test
Run the following command from the `$ROOTPATH` directory:
```
python -m evo_trans.experiments.test_df2
```
The result can be found in `$ROOTPATH/evo_trans/cachedir/visualization` directory.
