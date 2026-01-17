import numpy as np 
import skimage.color as skcol
from skimage.io import imsave, imread 
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve,  precision_score, accuracy_score, recall_score, f1_score
from sklearn.svm import SVC


import pickle 
import os
import time 
import sys 
import argparse
from contextlib import contextmanager


from libs.features import  BoVW, DCTFeatureExtractor, DCT_transform, SlidingWindows
from libs.classification import  svm_classificator


########################################################################
########    CONTEXTMANAGER
########################################################################


@contextmanager
def timing():
    start = time.time()
    yield
    end = time.time()
    print("To train this models it needs {} secound!".format(round(end-start,2)))


########################################################################
########    ARGPARSE
########################################################################


parser = argparse.ArgumentParser(description='Extracting command line arguments', add_help=True)
parser.add_argument("--Ausfuehrung",action="store",required=True)
parser.add_argument("--stride",action="store", type=int, default=6)
parser.add_argument("--anzahl_cluster",action="store",type=int,default= 4)
parser.add_argument("--iterationen",action="store", type=int, default= 150)
parser.add_argument("--C",action="store", type=float, default=1.0)
parser.add_argument("--gamma",action="store", type=float, default=0.05)
flags = parser.parse_args()


## Good Parameters
## --Ausfuehrung Task_1_1 --stride 5 --anzahl_cluster 16 --iterationen 100 --C 1.2 --gamma 0.0045

if flags.Ausfuehrung =="see_data_str":
     see_data_str = True
else: 
     see_data_str = False

if flags.Ausfuehrung == "Task_1_1":
     Task_1_1 = True
else:
     Task_1_1 = False

if flags.Ausfuehrung == "Test":
     Test = True
else: 
     Test = False      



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

# Train Data

lst = [] # empty list 
x = np.random.choice(range(1000), 100, replace = False) # generate 100 random indices

for i in x: 
    lst.append(background["train"][i]) # choose random 100 images based on random indices 

#create train dictionary 
dict_train = {"sweet_pepper": sweet_pepper["train"], "background":lst}


# Validation Data 

lst = []# empty list 
x = np.random.choice(range(500), 50, replace = False) # generate 50 random indices

for i in x: 
    lst.append(background["validation"][i]) # choose random 50 images based on random indices 

#create validation dictionary 
dict_validation = {"sweet_pepper": sweet_pepper["validation"], "background":lst}


# Evaluation data 

lst = []# empty list 
x = np.random.choice(range(500), 50, replace = False)# generate 50 random indices


for i in x: 
    lst.append(background["evaluation"][i])# choose random 50 images based on random indices 


#create evaluation dictionary 
dict_evaluation = {"sweet_pepper": sweet_pepper["evaluation"], "background":lst}


if see_data_str:

    for k,v in dict_train.items():
          print(k, len(v))

    for k,v in dict_validation.items():
          print(k, len(v))

    for k,v in dict_evaluation.items():
          print(k, len(v))


########################################################################
########    TASK1   TASK1   TASK1 
########################################################################


if Task_1_1:
     
    ####################################################
    # set flags 

    stride = flags.stride
    n_cluster = flags.anzahl_cluster
    iterations = flags.iterationen
    C = flags.C
    gamma = flags.gamma

    ####################################################
    # full dct features 
    get_features = DCTFeatureExtractor(stride= stride)
    full_features = get_features.full_features(dict_train)

    ####################################################
    # train k means in BoVW 
    
    with timing():
        objekt_bovw  = BoVW(num_clusters=n_cluster, iterations= iterations)
        objekt_bovw.fit(full_features)

    ####################################################
    # create instances from DCT_transform() and SlidingWindows()
    dct_extraction_1 = DCT_transform()
    sliding_window_extraction_1 = SlidingWindows(dct_extraction_1,stride = stride)

    ####################################################
    # SVM Instance

    clf_rbf =  SVC(kernel='rbf',probability=True, gamma=gamma, C = C)

    ####################################################
    # Instance from Class svm_classsifictor()
    # Required: Trainingsdata, classificator, trained bovw instace, feature extractor 
    svm_predictor = svm_classificator(X= dict_train, classifyer=clf_rbf, bovw= objekt_bovw, feat_extractor= sliding_window_extraction_1)

    ####################################################
    # lest classify the dict_validation 
    labels, prediction, probability_ = svm_predictor.svm_classification(dict_validation)

    #extract probability_
    probability = []

    for i in probability_: 
         probability.append(i[0][1])
    
    metrics = True

    if metrics:

        accuracy = accuracy_score(labels, prediction) # accuracy 
        precision = precision_score(labels, prediction) # precision
        recall = recall_score(labels, prediction) # recall 
        f1score = f1_score(labels, prediction)

        precision_rbf, recall_rbf, thresholds_rbf = precision_recall_curve(labels, probability)
        f1_scores = 2*precision_rbf*recall_rbf/(precision_rbf +recall_rbf+1e-10)
        idx_max_f1 = np.argmax(f1_scores)
        
        print("The Accuracy, Precision, Recall and F1Score for VALIDATION DATA ")
        print("The accuracy is  | {}".format(accuracy),"\n",
            "The precision is | {}".format(precision),"\n",
            "The recall is    | {}".format(recall), "\n",
            "The f1_score is  | {}".format(f1score))
        
 
        pltt = False 
        if pltt: 
            plt.figure()
            plt.plot(recall_rbf, precision_rbf, label="Precision-Recall Curve")
            plt.plot(recall_rbf[idx_max_f1], precision_rbf[idx_max_f1], "r*", markersize=12, label="Best F1 Score")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title("Precision-Recall Curve DCT-BoVW [Validation]")
            plt.legend()
            plt.tight_layout()
            #plt.savefig("precisionrecall_DCT_Validationdata.png")
            plt.show()
   
   
    ####################################################
    



    ########################################################################
    ########    EVALUATION DATA
    ########################################################################




    ####################################################
    
    
    # lest classify the dict_evaluation 
    labels_e, prediction_e, probability_e = svm_predictor.svm_classification(dict_evaluation)


    #extract probability_
    probability = []

    for i in probability_e: 
         probability.append(i[0][1])
    
    metrics = True

    if metrics:

        accuracy_e = accuracy_score(labels_e, prediction_e) # accuracy 
        precision_e = precision_score(labels_e, prediction_e) # precision
        recall_e = recall_score(labels_e, prediction_e) # recall 
        f1score_e = f1_score(labels_e, prediction_e)

        precision_rbf_e, recall_rbf_e, thresholds_rbf_e = precision_recall_curve(labels_e, probability)
        f1_scores = 2*precision_rbf_e*recall_rbf_e/(precision_rbf_e +recall_rbf_e+1e-10)
        idx_max_f1 = np.argmax(f1_scores)
        
        print("The Accuracy, Precision, Recall and F1Score for TEST DATA")
        print("The accuracy is  | {}".format(accuracy_e),"\n",
            "The precision is | {}".format(precision_e),"\n",
            "The recall is    | {}".format(recall_e), "\n",
            "The f1_score is  | {}".format(f1score_e))
        

        pltt = False 
        if pltt: 
            plt.figure()
            plt.plot(recall_rbf_e, precision_rbf_e, label="Precision-Recall Curve")
            plt.plot(recall_rbf_e[idx_max_f1], precision_rbf_e[idx_max_f1], "r*", markersize=12, label="Best F1 Score")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title("Precision-Recall Curve DCT-BoVW [Evaluation]")
            plt.legend()
            plt.tight_layout()
            #plt.savefig("precisionrecall_DCT_Evaluationdata.png")
            plt.show()

    
    save_model = False

    if save_model:

        if (accuracy_e > 0.65 and accuracy > 0.65 and recall_e > 0.65 and recall > 0.65 
        and precision > 0.65 and precision_e > 0.65 and f1score_e > 0.65 and f1score > 0.65):
            print("MODEL SAVED !!!!")

            pfad_zum_speichern = "DCT_Classificator.pkl"
            with open(pfad_zum_speichern, "wb") as datei:
                pickle.dump(svm_predictor, datei)

if Test: 
    
    pfad_zum_laden = "DCT_Classificator.pkl"
    
    with open(pfad_zum_laden, "rb") as datei:
        Classification = pickle.load(datei)


    for i in range(len(background["evaluation"])):
         
        if i < 15:
             print(i)
             Classification.classification(background["evaluation"][i])


    pfad ='/Users/phil/Desktop/Task_1/imgs/train_img_Sp2.png'
    bild = plt.imread(pfad)

    plt.figure()
    plt.imshow(bild)
    plt.show()
    Classification.classification(bild)
    


         




    

        
    




        




     