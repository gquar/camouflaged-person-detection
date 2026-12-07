# Credits and sources

## Images and masks

The study uses photographs of camouflage performances credited to Liu Bolin. Photo numbers refer to the oriented image grids used in the study. The links below identify the original works where a source is available. Gabe Quarranttey created the manual traces for Photos 7, 8, 17, and 24.

- Photo 3 depicts *Hiding in the City — Family Photo* by Liu Bolin. [Photograph and credit](https://ideas.ted.com/11-stunning-images-from-liu-bolin-the-disappearing-man/)
- Photo 7 depicts *Beijing Graffiti No. 1* by Liu Bolin. [Exhibition image](https://www.artrabbit.com/events/liu-bolin-vanishing-point)
- Photo 8 depicts *Panda* by Liu Bolin. [Eli Klein exhibition release](https://www.galleryek.com/attachment/en/559aad566aa72c9c3d07911a/TextTwoColumnsWithFile/55dceca34bd750bb7a0b0ed3)
- Photo 16 depicts *Head Portrait (Mao)* by Liu Bolin. [Photograph and credit](https://sichtbar.art/blog-uebersicht/liu-bolin-le-thtre-des-apparences-muse-de-lelyse)
- Photo 18 depicts *Hiding in Color* by Liu Bolin with artwork designed by Carlos Cruz-Diez. [Marión Art Gallery](https://www.mariongallery.com/en/2016-liu-bolin-en-panam-/)
- Photo 20 depicts the produce display seen in *Green Food* by Liu Bolin. [Gallery dossier](https://www.voir-et-dire.net/IMG/pdf/liubolin_dossier_de_presse_2013.pdf#page=10)

## Methods and software

- Dalal and Triggs, HOG (CVPR 2005), and Viola and Jones, cascade detection (CVPR 2001).
- Ge et al., YOLOX (arXiv 2021), Zuiderveld, CLAHE (1994), Akyon et al., SAHI (ICIP 2022), and Solovyev et al., weighted boxes fusion (2021).
- Rother, Kolmogorov, and Blake, GrabCut (ACM TOG 2004), and Perona and Malik, anisotropic diffusion (IEEE TPAMI 1990).
- Detector checkpoints came from Torchvision (RetinaNet v2, Faster R-CNN v2, FCOS, and SSDLite320), Ultralytics (YOLO11m and RT-DETR-L), OpenCV Zoo (NanoDet-Plus), and YOLOX (YOLOX-M).
- The implementation uses OpenCV. The segmentation evaluation also compares Adobe Photoshop object selections.
- Fresh detection uses the YOLOX-M ONNX checkpoint from the official YOLOX release. [YOLOX release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0), [upstream license](https://github.com/Megvii-BaseDetection/YOLOX/blob/main/LICENSE)
