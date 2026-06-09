python clip_inference.py --src_path $CDPATH/SYSU_CD \
                        --split train val test \
                        --img_split A B \
                        --model_name RN50 \
                        --class_names_path rscls.txt \
                        --device cuda:0 \
                        --tag 56_rn50

