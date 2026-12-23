# ActiveCar
#### An Individual Project Completed by Rhys Stewart



![Figure 1](data/notebooks/diagram_output_DASRSE/activecar_architecture_overview.png)

> Figure 1: overview of the ActiveCar closed-loop pipeline: saliency-guided foveal extraction (96 × 96 RGB), frozen ResNet-18 encoding, and 25 Hz SAC control from $o_{t} \in \mathbb{R}^{514}$ (using the ***DrivingAssistedSpectralResidualSaliencyEngine*** [DASRSE] in this example)


---

## Introduction

Welcome to ActiveCar. This repository serves the basis for research and investigation for the fifth year individual project at the University of Glasgow under the Computing Science Degree. This project is worth 60 credits. For more information, visit the [course catalogue](https://www.gla.ac.uk/coursecatalogue/course/?code=COMPSCI5073P). 

---

Before diving into the content, hypothesis, or the paper, it is important to understand what is being researched here. This will be discussed in the section below, but first some pre-requisites. 


### What is Active Vision?

>Active vision is a concept inspired by human biology; the idea that an observer can solve visual problems much more efficiently through dynamic movement of their sensory apparatus [1, 11] (in simpler terms, e.g., turning your head or squinting your eyes to see something more clearly) mirroring the biological "look to act" principles of human visual behaviour [4]

### What is Gymnasium?

>Gymnasium provides a standardised, interoperable API for reinforcement learning environments [8]. It ensures that the underlying RL algorithms can interact with the Assetto Corsa simulator in a reproducible manner. 


### What is Assetto Corsa?

[Assetto Corsa](https://store.steampowered.com/app/244210/Assetto_Corsa/) is an:

> "*advanced DirectX 11 graphics engine that recreates an immersive environment, dynamic lighting and realistic materials and surfaces. The advanced physics engine is being designed to provide a very realistic driving experience, including features and aspects of real cars, never seen on any other racing simulator such as tyre flat spots, heat cycles including graining and blistering, very advanced aerodynamic simulation with active movable aerodynamics parts controlled in real time by telemetry input channels, hybrid systems with kers and energy recovery simulation. Extremely detailed with single player and multiplayer options, exclusive licensed cars reproduced with the best accuracy possible, thanks to the official cooperation of Car Manufacturers. ASSETTO CORSA has been developed at the KUNOS Simulazioni R&D office, located just inside the international racing circuit of Vallelunga, allowing the team to develop the game with the cooperation of real world racing drivers and racing teams.*"

---

## Purpose and Aims

The purpose of this project is to answer the following research question: "*Can a camera-only RL agent learn high-speed autonomous driving from a single first-person foveated visual stream, substantially reducing perceptual and computational overhead without relying on multi-sensor arrays, multi-camera feeds, privileged telemetry, or pre-computed reference lines?*"


### How Will this be Achieved?

To determine whether a single foveated camera can support high-speed autonomous driving without multi-sensor fusion nor
reference-line guidance, developed will be a closed-loop active vision RL pipeline integrated with the Assetto Corsa Gym framework and simulator [42], showcased in [Figure 1.](#activecar). 


---

## File Structure and What to Expect

This project has the following directory structures:

```
ActiveCar/
├── data/
│   ├── Graphs
│   │   ├── /                               # 
│   │   └── /                               # 
│   │ 
│   ├── README.md                           # Description of data sources
│   ├── /                                   # 
│   ├── notebooks/                          # Jupyter Notebooks and Python Scripts used to visualise data from evaluations
│   │
│   ├── visualisations/                     # 
│   │   ├── /                               # 
│   │   ├── /                               # 
│   │   ├── /                               # 
│   │   └── /                               # 
│   │ 
│   └── /                                   # 
│
├── meetings/
│   └── README.md                           # Weekly supervisor meeting minutes
│
├── presentation/
│   ├── slides/                             # PowerPoint and PDF presentations
│   ├── figures/                            # Images and diagrams
│   └── references.md                       # Slide bibliography
│
├── src/
│   ├── /                                   # 
│   │   └──                                 # 
│   │
│   ├── /
│   │   └── /
│   │       ├── /                           # 
│   │       │   ├── /
│   │       │   ├── /
│   │       │   └── /
│   │       │
│   │       │
│   │       │
│   │       │
│   │       ├── README.md
│   │       └── user_manual.md
│   │ 
│   ├── tests/                               # 
│   │   ├── /                                # 
│   │   │   ├──                              # 
│   │   │   └──                              #
│   │
│   └── README.md                            # Source-level overview
│
├── .coveragerc                              # Exceptions for the PyTest coverage module (print statements and if main statements)
├── .gitignore                               # Files that the VC system should ignore
├── plan.md                                  # Project plan / milestones
├── pytest.ini                               # Sets up the PyTest module, pointing to directories and runtime instructions
├── README.md                                # Project overview
├── requirements.txt                         # Dependencies list (pip)
├── setup_project.sh                         # Helper script; creates virtual environments and runs project tests
└── timelog.md                               # A timelog of project completion                                   

```

This provides absolutely every directory within the project. For more information, most directories contain a further `README.md` to explain in-depth what can be found within. 

---

## Build Instructions

### Pre-requisites 

This project assumes a Windows 11-based Anaconda environment using an NVIDIA GPU. For others, there is support for Linux through the [WSL Setup Guide](WSL_Setup_Guide.md) and the [Linux Setup Guide by AC Gym](src/assetto_corsa_gym/INSTALL_Linux.md) (which will require some manual setup).

To get started, first clone the repository:

```bash
git clone https://github.com/BattmannWann/ActiveCar.git
```

Once the project has been cloned, continue with the following sections.

---

### Requirements

This project has been developed using Anaconda Prompt on a Windows 11 machine and is thus what is recommended to use. A [Linux alternative](src/assetto_corsa_gym/INSTALL_Linux.md) can be found by following the steps prescribed by the Assetto Corsa Gym project, but will require manual integration, not already supported, to use with this project; also available is a potential, untested WSL2 setup in [WSL_Setup_Guide.md](WSL_Setup_Guide.md).  

Additionally, models have been trained using a GPU however, these [notes](https://github.com/BattmannWann/The-VizDoom-Experience/wiki/Saving-Models-in-PyTorch#using-a-gpu) provide a detailed explanation of how to transfer models saved and trained on a GPU to the CPU and vice versa if required, and the project codebase will default to CPU usage during training if a CUDA device cannot be found. 

Specific requirements for packages and versions used can be found [here](requirements.txt). However, the following provides a quick summary:

- `Python`: Version **3.9.23**
- `Assetto Corsa`: **Default Public Version** (as specified by Steam, last updated $3^{rd}$ July, 2024); but most versions should be fine
- `Anaconda`: conda version **24.11.3** (used by this project specifically, but newer versions shouldn't cause issues)
- `PyTorch`: torch version **2.14.1**; torchivision **0.29.1**
- `NumPy`: version **2.5.4**

---

### Build Steps

#### `setup_project.bat` Method

For ease and proper project integration, this is handled with the `setup_project.bat` script (for Linux, please refer to the [WSL_Setup_Guide.md](WSL_Setup_Guide.md)). To use this, simply enter the following into an Anaconda Prompt:

```bash 
setup_project.bat
```
And then follow the on-screen instructions. This script can create the conda environment, install the dependencies, setup paths, then run some quick tests to ensure that everything was installed accordingly. The script also allows for hardware-specific torch installs, prompting the user whether they want to install for an NVIDIA GPU, CPU only, and the (experimental) AMD GPU support (requires some self-configuration prior).

---

#### Manual Installation

To install this project manually, you will want to complete the following:

```bash

#1. Create and activate the conda environment (feel free to change the name)
conda create -n p309 python=3.9 -y
conda activate p309


#2. Change into the ActiveCar directory
cd ActiveCar


#3. Setup project paths (examples below, may need to set paths to something more specific)

#ROOT
set "ROOT=%~dp0"

#AC Gym
set "AC_GYM_DIR=%ROOT%\src\assetto_corsa_gym\assetto_corsa_gym"

#Register discor & AssettoCorsaPlugin via a dedicated .pth file
set "DISCOR_PARENT=%ROOT%\src\assetto_corsa_gym\algorithm"
set "AC_PLUGIN_PARENT=%ROOT%\src\assetto_corsa_gym\assetto_corsa_gym"

python -c "import site, os; p = os.path.join(site.getsitepackages()[-1], 'discor_path.pth'); f = open(p, 'w'); [f.write(x + '\n') for x in [r'!DISCOR_PARENT!', r'!AC_PLUGIN_PARENT!'] if os.path.isdir(x)]; f.close(); print('[OK] Wrote:', p)"


#4. Install project dependencies
pip install -e "!AC_GYM_DIR!"

#Pin pip to version 24.0 for gym compatibility
python -m pip install "pip==24.0"

pip install -r requirements.txt


#5. (Optional) Configure an ipykernel to run jupyter notebooks
python -m ipykernel install --user --name p309 --display-name "Python (p309)"


#6. (Optional) Verify correct package installation
python -c "import torch, gym, cv2, mss, pygetwindow, omegaconf, discor; from AssettoCorsaEnv.ac_client import Client; print('\n===================================================\n[SUCCESS] AssettoCorsaEnv and all modules loaded!\n===================================================')"

```

---

### Conclusion

And that is all that is needed to build and activate the project dependencies. 

See the following if more information is needed:

- [Installing WSL](https://learn.microsoft.com/en-us/windows/wsl/install#:~:text=Install%20WSL%20command,-You%20can%20now&text=Open%20PowerShell%20in%20administrator%20mode,command%2C%20then%20restart%20your%20machine.&text=This%20command%20will%20enable%20the,the%20Ubuntu%20distribution%20of%20Linux.)

- [Project WSL Installation/Setup Guide](WSL_Setup_Guide.md)

- [Installing PyTorch for use with an AMD GPU](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?rocm-ver=10.2.0&fam=all&os=linux&pytorch-ver=2.15.0&i=docker&w=compute)

- [AC Gym's Linux Installation Guide](src/assetto_corsa_gym/INSTALL_Linux.md)

---

### Test Steps

Assumptions:

- You are in the project root to start with
- Your virtual environment has been activated and dependencies installed correctly
- You have permission to change file permissions (if not, replace `./` with `source`)


Instructions to run these tests are as follows:

---

```bash

```

---

All of these tests can also be run by the `setup_project.sh` script, on following the instructions presented on screen when running.

---

## Usage

Please consult the [`User Manual`]() for step-by-step instructions on how to use the files provided in this repository.

---

## Support

Please feel free to contact me regarding any queries, issues, or concerns using the [issues page](https://github.com/BattmannWann/ActiveCar/issues) or through email: 2682261s@gmail.com | 2682261s@student.gla.ac.uk

I am more than happy to discuss the project at any stage and provide demonstrations.

---

## Project Status

- Initiation stage has begun [week of 21/09/2026]


---

## Hardware Specifications

The following lists the hardware used by my machine but, this does not mean that these are the only hardware that can run the project:

- **CPU**: AMD Ryzen 5 5600X (12 Core)
- **GPU**: NVIDIA GeForce RTX 3060
- **Installed RAM**: 16.0 GB
- **OS**: Windows 11 Home 

---

### System Requirements

[Assetto Corsa](https://store.steampowered.com/app/244210/Assetto_Corsa/) (through Steam) provides the following recommended and best system requirements:

| Component      | Minimum                                                       | Recommended                                               |
| :---           | :---                                                          | :---                                                      |
| **OS \***      | Windows 7 SP1 / 8 / 8.1 / 10                                  | Windows 7 SP1 / 8 / 8.1 / 10                              |
| **Processor**  | AMD Athlon X2 2.8 GHz, Intel Core 2 Duo 2.4 GHz               | AMD Six-Core CPU, Intel Quad-Core CPU                     |
| **Memory**     | 2 GB RAM                                                      | 6 GB RAM                                                  |
| **Graphics**   | DirectX 10.1 (e.g. AMD Radeon HD 6450, Nvidia GeForce GT 460) | DirectX 11 (e.g. AMD Radeon 290x, Nvidia GeForce GTX 970) |
| **DirectX**    | Version 11                                                    | Version 11                                                |
| **Network**    | Broadband Internet connection                                 | Broadband Internet connection                             |
| **Storage**    | 15 GB available space                                         | 30 GB available space                                     |
| **Sound Card** | Integrated                                                    | Integrated                                                |
| **VR Support** | SteamVR or Oculus PC. Keyboard or gamepad required            | —                                                         |

*\* Starting January 1st, 2024, the Steam Client will only support Windows 10 and later versions.*

--- 

For reproducibility, this project utilises CUDA for faster GPU execution cycles during training, however, if CUDA is unavailable, then the codebase defaults to CPU execution. 
However, CUDA is strongly recommended where possible. 

---

## Bibliography

[1] John Aloimonos, Isaac Weiss, and Amit Bandyopadhyay. 1988. Active Vision. *International Journal of Computer Vision* 1, 4 (1988), 333–356. doi:10.1007/BF00133571

[2] M. M. Antony and R. Whenish. 2021. Advanced Driver Assistance Systems (ADAS). In *Automotive Embedded Systems: Key Technologies, Innovations, and Applications*, M. Kathiresh and R. Neelaveni (Eds.). Springer Nature Switzerland, Cham, 165–181.

[3] Ruzena Bajcsy, Yiannis Aloimonos, and John K. Tsotsos. 2018. Revisiting Active Perception. *Autonomous Robots* 42, 2 (2018), 177–196. doi:10.1007/s10514-017-9615-3

[4] Brendan Barrett and David B. Elliott. 2007. Assessment of Binocular Vision. In *Clinical Procedures in Primary Eye Care* (3rd ed.), David B. Elliott (Ed.). Butterworth-Heinemann, Edinburgh, 151–219. doi:10.1016/B978-0-7506-8896-3.50009-2

[5] Richard Bellman and E. Stanley Lee. 1984. History and Development of Dynamic Programming. *IEEE Control Systems Magazine* 4, 4 (1984), 24–28. doi:10.1109/MCS.1984.1104824

[6] R. K. Bhogal and A. Singh. 2025. A Comprehensive Review of ResNet-18: Architecture and Applications. In *Advances in Data-Driven Computing and Intelligent Systems (ADCIS 2024)*, Vol. 2, J. C. Bansal, S. Saha, C. A. Coello Coello, and H. Rathore (Eds.). Lecture Notes in Networks and Systems, Vol. 1333. Springer Nature, Singapore, 595–608.

[7] Daniel Bolya, Cheng-Yang Fu, Xiaoliang Dai, Peizhao Zhang, Christoph Feichtenhofer, and Judy Hoffman. 2023. Token Merging: Your ViT But Faster. In *International Conference on Learning Representations (ICLR)*.

[8] Sebastian Brechtel, Tobias Gindele, and Rüdiger Dillmann. 2014. Probabilistic Decision-Making Under Uncertainty for Autonomous Driving Using Continuous POMDPs. In *17th International IEEE Conference on Intelligent Transportation Systems (ITSC)*. 392–399. doi:10.1109/ITSC.2014.6957722

[9] Zoya Bylinskii, Tilke Judd, Aude Oliva, Antonio Torralba, and Frédo Durand. 2019. What Do Different Evaluation Metrics Tell Us About Saliency Models? *IEEE Transactions on Pattern Analysis and Machine Intelligence* 41, 3 (2019), 740–757. doi:10.1109/TPAMI.2018.2815601

[10] Eduardo F. Camacho and Carlos Bordons Alba. 2007. *Model Predictive Control* (2nd ed.). Springer-Verlag, London.

[11] Ian Chuang, Andrew Lee, Dechen Gao, Mohammad-Mehdi Naddaf-Sh, and Iman Soltani. 2025. Active Vision Might Be All You Need: Exploring Active Vision in Bimanual Robotic Manipulation. arXiv:2409.17435 [cs]. [http://arxiv.org/abs/2409.17435](http://arxiv.org/abs/2409.17435)

[12] Ian Chuang, Jinyu Zou, Andrew Lee, Dechen Gao, and Iman Soltani. 2026. Look, Focus, Act: Efficient and Robust Robot Learning via Human Gaze and Foveated Vision Transformers. arXiv:2507.15833 [cs.RO]. doi:10.48550/arXiv.2507.15833

[13] Xingshuai Dong and Massimiliano L. Cappuccio. 2024. Applications of Computer Vision in Autonomous Vehicles: Methods, Challenges and Future Directions. arXiv:2311.09093 [cs.CV]. doi:10.48550/arXiv.2311.09093

[14] Ján Drgoňa, Javier Arroyo, Iago Cupeiro Figueroa, David Blum, Krzysztof Arendt, Donghun Kim, Enric Perarnau Ollé, Juraj Oravec, Michael Wetter, Draguna L. Vrabie, and Lieve Helsen. 2020. All you need to know about model predictive control for buildings. *Annual Reviews in Control* 50 (2020), 190–232. doi:10.1016/j.arcontrol.2020.09.001

[15] Gunnar Farnebäck. 2003. Two-Frame Motion Estimation Based on Polynomial Expansion. In *Image Analysis (SCIA 2003)* (Lecture Notes in Computer Science, Vol. 2749). Springer, 363–370. doi:10.1007/3-540-45103-X_50

[16] Camilo Fosco, Anelise Newman, Pat Sukhum, Yun Bin Zhang, Nanxuan Zhao, Aude Oliva, and Zoya Bylinskii. 2020. How Much Time Do You Have? Modeling Multi-Duration Saliency. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*. 4472–4481. doi:10.1109/CVPR42600.2020.00453

[17] Andreas Geiger, Philip Lenz, and Raquel Urtasun. 2012. Are We Ready for Autonomous Driving? The KITTI Vision Benchmark Suite. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*. 3354–3361. doi:10.1109/CVPR.2012.6248074

[18] Tesfamichael Getahun and Ali Karimoddini. 2024. An Integrated Vision-Based Perception and Control for Lane Keeping of Autonomous Vehicles. *IEEE Transactions on Intelligent Transportation Systems* 25, 8 (2024), 9001–9015. doi:10.1109/TITS.2024.3376516

[19] B. Hartwig. 2019. 7 key robot applications in automotive manufacturing. *The Robot Report* (November 2019). [cited 2026 Mar 23]. [https://www.therobotreport.com/7-key-robot-applications-in-automotive-manufacturing/](https://www.therobotreport.com/7-key-robot-applications-in-automotive-manufacturing/)

[20] Valentin Hassler, Jonathan Henrich, Yohaï-Eliel Berreby, Haoze Zhu, and Alexander Ecker. 2026. FoAViS: Analyzing Learned Fixation Strategies in a Foveated Active Vision System. arXiv:2610.41987 [cs.CV]. doi:10.48550/arXiv.2610.41987

[21] Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. 2016. Deep Residual Learning for Image Recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*. 770–778. doi:10.1109/CVPR.2016.90

[22] Berthold K. P. Horn and Brian G. Schunck. 1981. Determining Optical Flow. *Artificial Intelligence* 17, 1–3 (1981), 185–203. doi:10.1016/0004-3702(81)90024-2

[23] Xiaodi Hou and Liqing Zhang. 2007. Saliency Detection: A Spectral Residual Approach. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*. 1–8. doi:10.1109/CVPR.2007.383267

[24] Leslie Pack Kaelbling, Michael L. Littman, and Anthony R. Cassandra. 1998. Planning and Acting in Partially Observable Stochastic Domains. *Artificial Intelligence* 101, 1–2 (1998), 99–134. doi:10.1016/S0004-3702(98)00023-X

[25] Justin Kerr, Kush Hari, Ethan Weber, Chung Min Kim, Brent Yi, Tyler Bonnen, Ken Goldberg, and Angjoo Kanazawa. 2025. Eye, Robot: Learning to Look to Act with a BC-RL Perception-Action Loop. In *Conference on Robot Learning (CoRL)*. arXiv:2506.10968. doi:10.48550/arXiv.2506.10968

[26] Charles Killick, Paul Henderson, J. Paul Siebert, and Gerardo Aragon-Camarasa. 2023. Foveation in the Era of Deep Learning. In *Proceedings of the British Machine Vision Conference (BMVC)*. arXiv:2308.14515.

[27] Michael F. Land and David N. Lee. 1994. Where We Look When We Steer. *Nature* 369, 6483 (1994), 742–744. doi:10.1038/369742a0

[28] Z. Li. 2024. Advances in Deep Reinforcement Learning for Computer Vision Applications. *Journal of Industrial Engineering and Applied Science* 2, 6 (2024), 16–26. [https://www.suaspress.org/ojs/index.php/JIEAS/article/view/v2n6a03](https://www.suaspress.org/ojs/index.php/JIEAS/article/view/v2n6a03)

[29] Timo Liljamo, Heikki Liimatainen, and Markus Pöllänen. 2018. Attitudes and Concerns on Automated Vehicles. *Transportation Research Part F: Traffic Psychology and Behaviour* 59 (2018), 24–44. doi:10.1016/j.trf.2018.08.010

[30] Shih-Chieh Lin, Yunqi Zhang, Chang-Hong Hsu, Matt Skach, Md E. Haque, Lingjia Tang, and Jason Mars. 2018. The Architectural Implications of Autonomous Driving: Constraints and Acceleration. In *Proceedings of the Twenty-Third International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*. 751–766. doi:10.1145/3173162.3173191

[31] H. Liu, T. Brailsford, and L. Bull. 2024. ResNet18 Performance: Impact of Network Depth and Image Resolution on Image Classification. In *Proceedings of the 2024 8th International Conference on Advances in Artificial Intelligence (ICAAI 2024)*. ACM, London, UK, 351–356.

[32] Henry X. Liu, Zhong Cao, Xintao Yan, Shuo Feng, and Qiujing Lu. 2025. Autonomous Vehicles: A Critical Review (2004–2024) and a Vision for the Future. *TechRxiv* (May 2025). doi:10.36227/techrxiv.174857767.78237989/v1

[33] Kang Liu, Zhuoqi Ma, Siyu Liang, Yunan Li, Xiyue Gao, Chao Liang, Kun Xie, and Qiguang Miao. 2026. Seeing Like Radiologists: Context- and Gaze-Guided Vision-Language Pretraining for Chest X-rays. arXiv:2603.26049 [cs.CV]. doi:10.48550/arXiv.2603.26049

[34] Volodymyr Mnih, Koray Kavukcuoglu, David Silver, Andrei A. Rusu, Joel Veness, Marc G. Bellemare, Alex Graves, Martin Riedmiller, Andreas K. Fidjeland, Georg Ostrovski, Stig Petersen, Charles Beattie, Amir Sadik, Ioannis Antonoglou, Helen King, Dharshan Kumaran, Daan Wierstra, Shane Legg, and Demis Hassabis. 2015. Human-Level Control Through Deep Reinforcement Learning. *Nature* 518, 7540 (2015), 529–533. doi:10.1038/nature14236

[35] Sebastian Montabone and Alvaro Soto. 2010. Human Detection Using a Mobile Platform and Novel Features Derived from a Visual Saliency Mechanism. *Image and Vision Computing* 28, 3 (2010), 391–402. doi:10.1016/j.imavis.2009.06.006

[36] Ronald R. Mourant and Thomas H. Rockwell. 1972. Strategies of Visual Search by Novice and Experienced Drivers. *Human Factors* 14, 4 (1972), 325–335. doi:10.1177/001872087201400405

[37] Jesús Muñoz-Bulnes, David Fernández-Llorca, Ignacio Parra, and Miguel Ángel Sotelo. 2017. Deep Fully Convolutional Networks for Road Detection Using Data Augmentation. In *2017 IEEE 20th International Conference on Intelligent Transportation Systems (ITSC)*. 1–6.

[38] Abhijeet Narwal. 2025. A Critical Growth Analysis of Industrial and Professional Services Robots Installed and in Operation Worldwide. *International Journal of Technology, Health and Sustainability* 1, 1 (2025), 25–30. [https://ijths.com/wp-content/uploads/2025/12/IJTHS-010116.pdf](https://ijths.com/wp-content/uploads/2025/12/IJTHS-010116.pdf)

[39] Chrystopher L. Nehaniv and Kerstin Dautenhahn. 2000. Of Hummingbirds and Helicopters: An Algebraic Framework for Interdisciplinary Studies of Imitation and Its Applications. In *Interdisciplinary Approaches to Robot Learning*, John Demiris and Andreas Birk (Eds.). World Scientific, Singapore, 136–161.

[40] Duc Tam Nguyen, Maximilian Dax, Chaithanya Kumar Mummadi, Thi-Phuong-Nhung Ngo, Thi Hoai Phuong Nguyen, Zhongyu Lou, and Thomas Brox. 2019. DeepUSPS: Deep Robust Unsupervised Saliency Prediction with Self-Supervision. In *Advances in Neural Information Processing Systems (NeurIPS)*, Vol. 32. 204–214. doi:10.48550/arXiv.1909.13055

[41] Kristen Pammer and C. Blink. 2018. Visual Processing in Expert Drivers: What Makes Expert Drivers Expert? *Transportation Research Part F: Traffic Psychology and Behaviour* 55 (2018), 353–364. doi:10.1016/j.trf.2018.03.009

[42] Kristen Pammer, Alexandra Raineri, Vanessa Beanland, Jason Bell, and Maria Borzycki. 2018. Expert Drivers Are Better Than Non-Expert Drivers at Rejecting Unimportant Information in Static Driving Scenes. *Transportation Research Part F: Traffic Psychology and Behaviour* 59 (2018), 389–400. doi:10.1016/j.trf.2018.09.020

[43] Dale Purves, George J. Augustine, David Fitzpatrick, Lawrence C. Katz, Anthony-Samuel LaMantia, James O. McNamara, and S. Mark Williams. 2001. Types of Eye Movements and Their Functions. In *Neuroscience* (2nd ed.). Sinauer Associates, Sunderland, MA. [https://www.ncbi.nlm.nih.gov/books/NBK10991/](https://www.ncbi.nlm.nih.gov/books/NBK10991/)

[44] Martin L. Puterman. 1994. *Markov Decision Processes: Discrete Stochastic Dynamic Programming* (1st ed.). John Wiley & Sons, Inc., New York, NY.

[45] J. Rabault, F. Ren, W. Zhang, H. Tang, and H. Xu. 2020. Deep Reinforcement Learning in Fluid Mechanics: A Promising Method for Both Active Flow Control and Shape Optimization. doi:10.13140/RG.2.2.29692.28800

[46] A. Raffin, A. Hill, A. Gleave, A. Kanervisto, M. Ernestus, and N. Dormann. 2021. Stable-Baselines3: Reliable Reinforcement Learning Implementations. *Journal of Machine Learning Research* 22 (2021), 1–8. [https://jmlr.org/papers/volume22/20-1364/20-1364.pdf](https://jmlr.org/papers/volume22/20-1364/20-1364.pdf)

[47] G. Rangel, J. C. Cuevas-Tello, J. Nunez-Varela, C. Puente, and A. G. Silva-Trujillo. 2024. A Survey on Convolutional Neural Networks and Their Performance Limitations in Image Recognition Tasks. *Journal of Sensors* 2024, 1 (2024), 2797320. [https://onlinelibrary.wiley.com/doi/abs/10.1155/2024/2797320](https://onlinelibrary.wiley.com/doi/abs/10.1155/2024/2797320)

[48] Adrian Remonda, Nicklas Hansen, Ayoub Raji, Nicola Musiu, Marko Bertogna, Eduardo Veas, and Xiaolong Wang. 2024. A Simulation Benchmark for Autonomous Racing with Large-Scale Human Data. In *Advances in Neural Information Processing Systems (NeurIPS)*, Vol. 37. 102078–102100. doi:10.52202/079017-3240

[49] Stuart J. Russell and Peter Norvig. 2021. *Artificial Intelligence: A Modern Approach* (4th ed.). Pearson, Hoboken, NJ.

[50] SAE International. 2021. *Taxonomy and Definitions for Terms Related to Driving Automation Systems for On-Road Motor Vehicles*. Surface Vehicle Recommended Practice J3016_202104. SAE International. doi:10.4271/J3016_202104

[51] Tanner Schmidt and Richard Newcombe. 2025. Segment This Thing: Foveated Tokenization for Efficient Point-Prompted Segmentation. arXiv:2506.11131 [cs.CV]. doi:10.48550/arXiv.2506.11131

[52] Julien R. Serres and Stéphane Viollet. 2018. Insect-Inspired Vision for Autonomous Vehicles. *Current Opinion in Insect Science* 30 (2018), 46–51. doi:10.1016/j.cois.2018.09.005

[53] Ekta Sood, Fabian Kögel, Philipp Müller, Dominike Thomas, Mihai Bace, and Andreas Bulling. 2021. Multimodal Integration of Human-Like Attention in Visual Question Answering. arXiv:2109.13139 [cs.CV]. doi:10.48550/arXiv.2109.13139

[54] Marvin Teichmann, Michael Weber, J. Marius Zöllner, Roberto Cipolla, and Raquel Urtasun. 2016. MultiNet: Real-Time Joint Semantic Reasoning for Autonomous Driving. arXiv:1612.07695 [cs.CV]. doi:10.48550/arXiv.1612.07695

[55] Mark Towers, Ariel Kwiatkowski, Jordan Terry, John U. Balis, Gianluca De Cola, Tristan Deleu, Manuel Goulão, Andreas Kallinteris, Markus Krimmel, Arjun KG, Rodrigo Perez-Vicente, Andrea Pierré, Sander Schulhoff, Jun Jet Tai, Hannah Tan, and Omar G. Younis. 2025. Gymnasium: A Standard Interface for Reinforcement Learning Environments. arXiv:2407.17032 [cs]. doi:10.48550/arXiv.2407.17032

[56] S. Trehan and S. Aakur. 2021. Towards Active Vision for Action Localization with Reactive Control and Predictive Learning. doi:10.48550/arXiv.2111.05448

[57] Harry Wechsler. 1990. Active Perception. In *Computational Vision*. Elsevier, 248–300. doi:10.1016/B978-0-12-741245-0.50012-9

[58] Wenli Xiao, Haoru Xue, Tony Tao, Dvij Kalaria, John M. Dolan, and Guanya Shi. 2024. AnyCar to Anywhere: Learning Universal Dynamics Model for Agile and Adaptive Mobility. arXiv:2409.15783 [cs.RO]. doi:10.48550/arXiv.2409.15783

[59] B. Yosha. 2023. 5 Top Self-Driving Car Manufacturers. *Yosha Law Firm - Personal Injury Lawyers* (February 2023). [cited 2026 Mar 23]. [https://yoshalawfirm.com/blog/5-top-self-driving-car-manufacturers/](https://yoshalawfirm.com/blog/5-top-self-driving-car-manufacturers/)

[60] Karyna Zhou Zhang. 2024. Applications and Prospects of AI in Autonomous Cars – Take Tesla as an Example. In *2nd International Conference on Mechatronic Automation and Electrical Engineering (ICMAEE 2024)*. Institution of Engineering and Technology (IET), Nanjing, China, 355–360. doi:10.1049/icp.2024.4527

[61] Chunyu Zhao, Wentao Mu, Xian Zhou, Wenbo Liu, Fei Yan, and Tao Deng. 2025. SalM²: An Extremely Lightweight Saliency Mamba Model for Real-Time Cognitive Awareness of Driver Attention. In *Proceedings of the Thirty-Ninth AAAI Conference on Artificial Intelligence (AAAI-25)*. 1647–1655. arXiv:2502.16214.