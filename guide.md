# Guide to Use TQT 

A normal way to use TQT to make your own NN quantized is as followed.

1. Make network quantized: Rewrite the nn model with `tqt.fold.sharequant`, and replace the `torch.nn` with `tqt.function`. 
2. Find the quantization threshold: Keep the forward unquantized, add hooks and do a forward with a test batch of 50 or more images. Then make the network quantized and run `tqt.threshold.init_network`.
3. Fold the network: Rebuild the network with folded modules, then save the state dictionary.

Then we can retrain the nn.

1. Configure the bitwidth: Config each bitwidth with `tqt.config` 
2. Fold the network and load the state dictionary. 
3. Divide all parameters into two groups: QuantP and NormalP. The former is composed with every threshold and has a larger learning rate. 
4. After some epochs freeze the BN.  

A detailed example could be fetch at [QuantizationPool](https://github.com/PannenetsF/QuantizationPool).