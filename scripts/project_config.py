"""Shared protocol and verified bibliography for both project documents."""
TITLE = 'Effects of Brightness and Color Augmentation on Satellite Image Classification Robustness'
DATASET_REVISION = 'b4e28552cd5f3932b6abc37eb20d3e84901ad728'
MODEL_REVISION = 'bbd144b3e5565108aad885f145491d11bc6ce807'
PROTOCOL = {
    'model': 'timm/resnet18.tv_in1k', 'regime': 'full_fine_tuning',
    'batch_size': 32, 'learning_rate': 1e-4, 'max_epochs': 10,
    'seeds': [507,508,509], 'geometric_augmentation': False,
    'training_brightness': [.75,1.25], 'training_saturation': [.5,1.5],
    'order': ['brightness','saturation'], 'backend': 'Pillow',
    'brightness_tests': [.5,.75,1.25,1.5], 'saturation_tests': [0.,.5,1.5,2.],
    'in_range': [('brightness',.75),('brightness',1.25),('saturation',.5),('saturation',1.5)],
    'out_of_range': [('brightness',.5),('brightness',1.5),('saturation',0.),('saturation',2.)],
    'bootstrap_repeats': 2000, 'bootstrap_level': .95,
    'checkpoint_metric': 'clean_validation_macro_f1',
}
# Each tuple is (IEEE-style entry HTML, verified source URL, compact link label).
refs = [
    ('P. Helber, B. Bischke, A. Dengel, and D. Borth, "EuroSAT: A Novel Dataset and Deep Learning Benchmark for Land Use and Land Cover Classification," <i>IEEE J. Sel. Topics Appl. Earth Observ. Remote Sens.</i>, vol. 12, no. 7, pp. 2217-2226, 2019.', 'https://doi.org/10.1109/JSTARS.2019.2918242', 'doi:10.1109/JSTARS.2019.2918242'),
    ('PyTorch Image Models, 2024, "timm/eurosat-rgb," <i>Hugging Face dataset card</i>, revision b4e28552cd5f3932b6abc37eb20d3e84901ad728. Accessed Nov. 23, 2026.', 'https://huggingface.co/datasets/timm/eurosat-rgb', 'https://huggingface.co/datasets/timm/eurosat-rgb'),
    ('PyTorch Image Models, 2025, "timm/resnet18.tv_in1k," <i>Hugging Face model card</i>, revision bbd144b3e5565108aad885f145491d11bc6ce807. Accessed Nov. 23, 2026.', 'https://huggingface.co/timm/resnet18.tv_in1k', 'https://huggingface.co/timm/resnet18.tv_in1k'),
    ('K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in <i>Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)</i>, 2016, pp. 770-778.', 'https://doi.org/10.1109/CVPR.2016.90', 'doi:10.1109/CVPR.2016.90'),
    ('X. Li, Y. Tao, S. Zhang, S. Liu, Z. Xiong, C. Luo, L. Liu, M. Pechenizkiy, X. X. Zhu, and T. Huang, "REOBench: Benchmarking Robustness of Earth Observation Foundation Models," in <i>Adv. Neural Inf. Process. Syst. (NeurIPS)</i>, 2025.', 'https://arxiv.org/abs/2505.16793', 'arXiv:2505.16793'),
    ('Y. Cong, S. Khanna, C. Meng, P. Liu, E. Rozi, Y. He, M. Burke, D. B. Lobell, and S. Ermon, "SatMAE: Pre-training Transformers for Temporal and Multi-Spectral Satellite Imagery," in <i>Adv. Neural Inf. Process. Syst.</i>, vol. 35, 2022, pp. 197-211.', 'https://proceedings.neurips.cc/paper_files/paper/2022/hash/01c561df365429f33fcd7a7faa44c985-Abstract-Conference.html', 'https://proceedings.neurips.cc/paper_files/paper/2022/hash/01c561df365429f33fcd7a7faa44c985-Abstract-Conference.html'),
    ('F. Liu, D. Chen, Z. Guan, X. Zhou, J. Zhu, Q. Ye, L. Fu, and J. Zhou, "RemoteCLIP: A Vision Language Foundation Model for Remote Sensing," <i>IEEE Trans. Geosci. Remote Sens.</i>, vol. 62, Art. no. 5622216, 2024.', 'https://doi.org/10.1109/TGRS.2024.3390838', 'doi:10.1109/TGRS.2024.3390838'),
    ('S. Mei, J. Lian, X. Wang, Y. Su, M. Ma, and L.-P. Chau, "A Comprehensive Study on the Robustness of Deep Learning-Based Image Classification and Object Detection in Remote Sensing: Surveying and Benchmarking," <i>J. Remote Sens.</i>, vol. 4, Art. no. 0219, 2024.', 'https://doi.org/10.34133/remotesensing.0219', 'doi:10.34133/remotesensing.0219'),
    ('D. Hendrycks and T. Dietterich, "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations," in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2019.', 'https://arxiv.org/abs/1903.12261', 'arXiv:1903.12261'),
    ('D. Hendrycks, N. Mu, E. D. Cubuk, B. Zoph, J. Gilmer, and B. Lakshminarayanan, "AugMix: A Simple Data Processing Method to Improve Robustness and Uncertainty," in <i>Proc. Int. Conf. Learn. Represent. (ICLR)</i>, 2020.', 'https://arxiv.org/abs/1912.02781', 'arXiv:1912.02781'),
    ('M. Willbo, A. Pirinen, J. Martinsson, E. Listo Zec, O. Mogren, and M. Nilsson, "Impacts of Color and Texture Distortions on Earth Observation Data in Deep Learning," <i>arXiv preprint <link href="https://arxiv.org/abs/2403.04385" color="#245f82">arXiv:2403.04385</link></i>, 2024.', 'https://arxiv.org/abs/2403.04385', ''),
    ('R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge, and F. A. Wichmann, "Shortcut learning in deep neural networks," <i>Nature Mach. Intell.</i>, vol. 2, no. 11, pp. 665-673, 2020.', 'https://doi.org/10.1038/s42256-020-00257-z', 'doi:10.1038/s42256-020-00257-z'),
    ('M. Neumann, A. S. Pinto, X. Zhai, and N. Houlsby, "In-domain representation learning for remote sensing," <i>arXiv preprint <link href="https://arxiv.org/abs/1911.06721" color="#245f82">arXiv:1911.06721</link></i>, 2019.', 'https://arxiv.org/abs/1911.06721', ''),
    ('L. Risser, A. Picard, L. Hervier, and J.-M. Loubes, "A survey of Identification and mitigation of Machine Learning algorithmic biases in Image Analysis," <i>arXiv preprint <link href="https://arxiv.org/abs/2210.04491" color="#245f82">arXiv:2210.04491</link></i>, 2022.', 'https://arxiv.org/abs/2210.04491', ''),
    ('University of Michigan, "U-M Guidance for Students," <i>U-M Generative AI</i>. Accessed Nov. 23, 2026.', 'https://genai.umich.edu/resources/students', 'https://genai.umich.edu/resources/students'),
]
