# TQT's modules

This page introduced the modules used in TQT. 

## Function 

`tqt.function` is a re-implement of `torch.nn`, providing typical functions used in nn. 

As a template, the forward could be done in two ways: quant or not. In the no-quant mode, the forward will just do the same thing as the `torch.nn`. In the quant mode of module with parameters, the parameters will be quantized first, then do the forward with it. In the quant mode of module doing the activation, the input will be activated to fixed point. 

Every weight or activation tensor are wrapped with the `tqt.function.qsigned/qunsigned` to get the related forward values and backward gradients.

Noted that, the inter-output between parameter-module and acitivation module is floating. This should be fixed in `tqt.fold`. 

Ref: [TQT paper](https://arxiv.org/abs/1903.08066).

## Threshold

`tqt.threshold` provides threshold initialization ways for weight, bias and activation. 

For weight and bias:
- max
- 3sd 
- ignore

For activation:
- kl
- ignore

The ignore is a way that you write your own initial value for specific type of value(weight/bias/activation).

Though `kl` is recommended for acivations by TQT paper, but we found the `max` more useful and it's also recommended by TQT 4bit white paper.

Ref: [TQT paper](https://arxiv.org/abs/1903.08066).
[TQT whitepaper](https://www.xilinx.com/support/documentation/white_papers/wp521-4bit-optimization.pdf)

## Fold 

`tqt.fold` does the dirty thing of compute graph rebuild. As the torch has a dynamic graph, so there will be some tricks in the guide. 

The fold modules provide these types: 
- Conv-BN-ReLU 
- Conv-BN 
- Share-Quant 
- ShiftAdder-BN-ReLu 
- ShiftAdder-BN

Ref: [TQT whitepaper](https://www.xilinx.com/support/documentation/white_papers/wp521-4bit-optimization.pdf)


## Config 

`tqt.config` could configure each type of bitwidth. 

## Utils

`tqt.utils` will do the quantization and bn freezing for the whole net work. 