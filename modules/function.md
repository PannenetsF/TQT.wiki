`tqt.function` is a re-implement of `torch.nn`, providing typical functions used in nn. 

As a template, the forward could be done in two ways: quant or not. In the no-quant mode, the forward will just do the same thing as the `torch.nn`. In the quant mode of module with parameters, the parameters will be quantized first, then do the forward with it. In the quant mode of module doing the activation, the input will be activated to fixed point. 

Noted that, the inter-output between parameter-module and acitivation module is floating. This should be fixed in `tqt.fold`.