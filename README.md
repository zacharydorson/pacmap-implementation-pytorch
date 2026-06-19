# PaCMAP Implementation 

Implementation of [PaCMAP](https://arxiv.org/abs/2012.04456), a manifold learning method for finding low-dimensional embeddings of high-dimensional datasets.

We sample 3 collections of pairs of datapoints representing nearby pairs, medium distance pairs, and far pairs. Using a scheduled loss function based on the near/medium/far split we train lower-dimensional embeddings with gradient descent. This allows our embeddings to preserve both local and global structures present in the original data.

The notebook shows the 2-dimensional embeddings for MNIST and the [mammoth](https://3d.si.edu/object/3d/mammuthus-primigenius-blumbach:341c96cd-f967-4540-8ed1-d3fc56d31f12) dataset. Pictured below are the MNIST and mammoth embeddings produced from this implementation. We color the MNIST embeddings by their true label.


<img src="figures/mammoth_embeddings.png" width="300" height="250">

<img src="figures/mnist_embeddings.png" width="300" height="250">

### Running

Running the notebook outputs the loss curves and embeddings for the two datasets. It requires torch, torchvision, numpy, matplotlib, scikit-learn, and tqdm. The MNIST dataset is downloaded automatically through torchvision, and the mammoth point cloud is included in the repository. 

To install dependencies and run, use the commands

```
pip install -r requirements.txt
jupyter notebook pacmap.ipynb
```


### Limitations

As this was an educational project, the pair sampling and optimization were not heavily tuned. The official implementation is recommended for serious applications.
