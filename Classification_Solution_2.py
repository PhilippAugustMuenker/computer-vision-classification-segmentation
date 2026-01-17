import numpy as np 
import skimage.color as skcol
from skimage.io import imsave, imread 
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve,  precision_score, accuracy_score, recall_score, f1_score
from sklearn.neural_network import MLPClassifier

import pickle 
import os
import time 
import sys 
import argparse
from contextlib import contextmanager

from libs.classification import  MLP_Klassifikator


parser = argparse.ArgumentParser(description='Extracting command line arguments', add_help=True)
parser.add_argument("--run",action="store",required=True)
parser.add_argument("--versteckte_schichten", nargs='+', type=int, default=[256])
parser.add_argument("--epochen", action='store', type=int, default=10 )
flags = parser.parse_args()



########################################################################
########    CONTEXTMANAGER
########################################################################


@contextmanager
def timing():
    start = time.time()
    yield
    end = time.time()
    print("To train this models it needs {} secound!".format(round(end-start,2)))


if flags.run =="see_data_str":
     see_data_str = True
else: 
     see_data_str = False

if flags.run == "Task_1_1":
     Task_1_1 = True
else:
     Task_1_1 = False



########################################################################
########    LOAD THE PICKLE
########################################################################


# SweetPepper
with open("files/Q2_SP_dict.pkl", "rb") as bg: 
        sweet_pepper=pickle.load(bg)

# Background 
with open("files/Q2_BG_dict.pkl", "rb") as bg: 
        background=pickle.load(bg)


"""

    ######## Data 

    Prepare data 

    Looking at the data, we see that the training, vaildation and evaluation data are unbalanced ! 
    In order to train the pipeline I have decided to 
    to randomly select 100 from the Background section! 
    From the category SweetPepper 100 training images are available, I keep these. 

"""


# train data 

background_lst = [] 
x = np.random.choice(range(1000), 100, replace = False)

for i in x: 
    background_lst.append(background["train"][i])


sp_train_mlp = sweet_pepper["train"]
bg_train_mlp = background_lst

# validation data 

background_lst_val = []
x = np.random.choice(range(500), 50, replace = False)
for i in x: 
    background_lst_val.append(background["validation"][i])


sp_val_mlp = sweet_pepper["validation"]
bg_val_mlp = background_lst_val

# evaluation data 

background_lst_eval = []
x = np.random.choice(range(500), 50, replace = False)
for i in x: 
    background_lst_eval.append(background["evaluation"][i])


sp_eval_mlp = sweet_pepper["evaluation"]
bg_eval_mlp = background_lst_eval



if see_data_str: 
    print("Train Data:", "\n","SweetPepper", len(sp_train_mlp), "\n", "Background", len(bg_train_mlp))
    print("Validation Data:", "\n","SweetPepper", len(sp_val_mlp), "\n", "Background", len(bg_val_mlp))
    print("Validation Data:", "\n","SweetPepper", len(sp_eval_mlp), "\n", "Background", len(bg_eval_mlp))




if Task_1_1:
        

    # data preprocessing 

    #train data 
    train_con = sp_train_mlp+bg_train_mlp

    #train labels 
    train_labels = [0]*len(sp_train_mlp) + [1]*len(bg_train_mlp)


    #validation data 
    validation_con = sp_val_mlp+bg_val_mlp

    #validation labels
    validation_labels = [0]*len(sp_val_mlp) + [1]*len(bg_val_mlp)

    #evaluation data 
    evaluation_con = sp_eval_mlp+bg_eval_mlp

    #validation labels
    evaluation_labels = [0]*len(sp_eval_mlp) + [1]*len(bg_eval_mlp)

    # flatten the images and store in list 

    #training
    train = []

    for i in train_con: 
        train.append(i.reshape(-1)) # 64x64x3 -> (12288,) -> (64*64*3)

    #validation 
    val = []

    for i in validation_con:
            val.append(i.reshape(-1))


    #evaluation  
    eval = []

    for i in evaluation_con:
            eval.append(i.reshape(-1))


    # create instance from MLPClassifier()
    clf = MLPClassifier(random_state=1, max_iter=300)
    with timing():
        clf.fit(train,train_labels)


    pred = clf.predict(val)
    acc = accuracy_score(validation_labels, pred)

    print("Test accuracy of the MLP is: {} ".format(acc))


    # Precision Recall Validation data
    probs = clf.predict_proba(val)[:, 1]
    precision, recall, _ = precision_recall_curve(validation_labels, probs)

    f1_scores = 2*precision*recall/(precision +recall+1e-10)
    idx_max_f1 = np.argmax(f1_scores)

    pltt = False 
    if pltt: 
        plt.figure()
        plt.plot(recall, precision, label="Precision-Recall Curve")
        plt.plot(recall[idx_max_f1], precision[idx_max_f1], "r*", markersize=12, label="Best F1 Score")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve MLP Klassifikation [Validation]")
        plt.legend()
        plt.tight_layout()
        plt.savefig("precisionrecall_MLP_Val.png")
        plt.show()
    


    # Precision Recall Evaluation data
    probs = clf.predict_proba(eval)[:, 1]
    precision, recall, _ = precision_recall_curve(evaluation_labels, probs)

    f1_scores = 2*precision*recall/(precision +recall+1e-10)
    idx_max_f1 = np.argmax(f1_scores)

    pltt = False 
    if pltt: 
        plt.figure()
        plt.plot(recall, precision, label="Precision-Recall Curve")
        plt.plot(recall[idx_max_f1], precision[idx_max_f1], "r*", markersize=12, label="Best F1 Score")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve MLP Klassifikation [Evaluation]")
        plt.legend()
        plt.tight_layout()
        plt.savefig("precisionrecall_MLP_Eval.png")
        plt.show()

    clss = MLP_Klassifikator(clf)


    save_model = True

    if save_model:


        print("MODEL SAVED !!!!")

        pfad_zum_speichern = "MLP_Classificator.pkl"
        with open(pfad_zum_speichern, "wb") as datei:
            pickle.dump(clss, datei)


    # pfad = '/Users/phil/Desktop/gebüsch.webp'
    # im = imread(pfad)
    # #scaled_matrix = (im * 255).astype(np.uint8)        
    # clss.classification(im)    




    

    






         


