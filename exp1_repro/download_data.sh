#!/bin/sh
# Downloads MNIST (idx files) and CIFAR-10 (python batches) into ./data
set -e
mkdir -p data/MNIST/raw && cd data/MNIST/raw
for f in train-images-idx3-ubyte train-labels-idx1-ubyte t10k-images-idx3-ubyte t10k-labels-idx1-ubyte; do
  [ -f $f.gz ] || curl -sSLO https://ossci-datasets.s3.amazonaws.com/mnist/$f.gz
done
cd ../..
[ -d cifar-10-batches-py ] || (curl -sSLO https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz && tar xzf cifar-10-python.tar.gz && rm cifar-10-python.tar.gz)
echo "data ready"; ls
