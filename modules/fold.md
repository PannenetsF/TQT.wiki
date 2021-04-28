`tqt.fold` does the dirty thing of compute graph rebuild. As the torch has a dynamic graph, so there will be some tricks in the guide.

The fold modules provide these types: 
- Conv-BN-ReLU 
- Conv-BN 
- Share-Quant 