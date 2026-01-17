import numpy as np 
import skimage.color as skcol
from skimage.io import imsave, imread 
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_curve,  precision_score, accuracy_score, recall_score, f1_score
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier

import pickle 
import os
import time 
import sys 
import argparse

from libs.features import  BoVW, DCTFeatureExtractor, DCT_transform, SlidingWindows
from libs.classification import  templatematch, svm_classificator


parser = argparse.ArgumentParser(description='Extracting command line arguments', add_help=True)
parser.add_argument("--Ausfuehrung",action="store",required=True)
parser.add_argument("--stride",action="store", type=int, default=4)
parser.add_argument("--anzahl_cluster",action="store",type=int,default= 4)
parser.add_argument("--iterationen",action="store", type=int, default= 150)
parser.add_argument("--C",action="store", type=float, default=1.0)
parser.add_argument("--versteckte_schichten", nargs='+', type=int, default=[256])
parser.add_argument("--epochen", action='store', type=int, default=10 )
flags = parser.parse_args()
print(flags)



if flags.Ausfuehrung == "Task_1_1":
     Task_1_1 = True
else:
     Task_1_1 = False

if flags.Ausfuehrung == "Task_1_2":
     Task_1_2 = True
else:
     Task_1_2 = False



## COMMAND LINE
#python3 Task_2.py --stride 4 --anzahl_cluster 4 --iterationen 400

####################################################
# load data 


# SweetPepper
with open("files/Q2_SP_dict.pkl", "rb") as bg: 
        sweet_pepper=pickle.load(bg)

# Background 
with open("files/Q2_BG_dict.pkl", "rb") as bg: 
        background=pickle.load(bg)

## save img's
# for  i in range(len(background["train"])):
#         imsave("train{}.png".format(i), background["train"][i]) 


# Train Data 
lst = []
x = np.random.choice(range(1000), 100, replace = False)

for i in x: 
    lst.append(background["train"][i])


dict_train = {"sweet_pepper": sweet_pepper["train"], "background":lst}

# have a look at train data 
for k,v in dict_train.items():
    print(k, len(v))


# have a look at the str  
# p = 0 
# for k,v in dict_train.items():
#      print(k)
#      for i in v:
#           print(i.shape, p)
#           p += 1

# Validation data 

lst = []
x = np.random.choice(range(500), 50, replace = False)


for i in x: 
    lst.append(background["validation"][i])


dict_validation = {"sweet_pepper": sweet_pepper["validation"], "background":lst}

# have a look at validation data
for k,v in dict_validation.items():
    print(k, len(v))



# Evaluation data 


lst = []
x = np.random.choice(range(500), 50, replace = False)


for i in x: 
    lst.append(background["evaluation"][i])


dict_evaluation = {"sweet_pepper": sweet_pepper["evaluation"], "background":lst}




if Task_1_1:

    ####################################################
    # set flags 
    stride = flags.stride
    n_cluster = flags.anzahl_cluster
    iterations = flags.iterationen

    ####################################################
    # full dct features 
    get_features = DCTFeatureExtractor(stride= stride)
    full_features = get_features.full_features(dict_train)

    print(full_features.shape)

    ####################################################
    # train k means in bovw 
    beginn = time.time()
    objekt_bovw  = BoVW(num_clusters=n_cluster, iterations= iterations)
    objekt_bovw.fit(full_features)
    ende = time.time()-beginn
    print("Dieses Model braucht {} sekunden um trainiert zu werden.".format(ende))


    ####################################################
    # fratures for each class
    class_features_template = get_features.class_features(dict_train)


    tmatch = templatematch(objekt_bovw)
    tmatch.fit(class_features_template)


    ####################################################
    # do prediction 

    # create instance for feature extraction 
    dct_extraction = DCT_transform()
    sliding_window_extraction = SlidingWindows(dct_extraction,stride = stride)


    label, pred = [], [] # labels und Vorhersage 
    start = True 
    for i, (k,v) in enumerate(dict_validation.items()): # gehe durch das dict dict_validation
        for f in v: # gehe durch jeden Eintragswert -> jedes Value speichert hier 50 Bilder 
            label.append(i) # speicher für alle eintrage im ersten value eine null, dann für den zweiten eine 1 
            gray_im  = skcol.rgb2gray(f) # to grayscale  
            feat = sliding_window_extraction.extraction(gray_im) # extrahiere aus jedem Bild features  
            p, s = tmatch.predict(feat)  # übergebe diese tmachts und bestimme die kovergenz zu den bekannten histogrammen 
            pred.append(p) 
            if start:
                scores = s
                start = False
            else:
                scores = np.vstack((scores, s))


    acc = accuracy_score(label, pred)
    print("The accuracy is {}".format(acc))



    ###################################################################
    #SUPPORT VECTOR MACHINE
    ###################################################################


    dct_extraction_1 = DCT_transform()
    sliding_window_extraction_1 = SlidingWindows(dct_extraction,stride = stride)

    # create SVM Instances 
    clf_lin = SVC(kernel='linear', C=flags.C,probability=True)
    clf_rbf =  SVC(kernel='rbf',probability=True)

    # Create Predictor Instance 
    
    svm_predictor =     svm_classificator(X= dict_train, classifyer=clf_rbf, bovw= objekt_bovw, feat_extractor= sliding_window_extraction_1)
    svm_predictor_lin = svm_classificator(X= dict_train, classifyer=clf_lin, bovw= objekt_bovw, feat_extractor= sliding_window_extraction_1)



    ###################################################################
    # METRICS FOR VALIDATION DATA 
    ###################################################################

    labels, pred, prob = svm_predictor.svm_classification(dict_validation)
    labels_l, pred_l, prob_l = svm_predictor_lin.svm_classification(dict_validation)

    acc_rbf_val = accuracy_score(labels, pred)
    print("Accuracy of the rbf SVM based BoVW is: {:0.04f}".format(acc_rbf_val))

    acc_lin = accuracy_score(labels_l, pred_l)
    print("Accuracy of the lin SVM based BoVW is: {:0.04f}".format(acc_lin))

    # for i in prob:
    #      print(i.shape)


    probs_class_1 = []
    for prob in prob:
        probs_class_1.append(prob[0][1])

    probs_class_2 = []
    for prob in prob_l:
        probs_class_2.append(prob[0][1])

    precision_rbf, recall_rbf, thresholds_rbf = precision_recall_curve(labels, probs_class_1)
    f1_scores = 2*precision_rbf*recall_rbf / (precision_rbf + recall_rbf + 1e-10)
    idx_max_f1 = np.argmax(f1_scores)


    precision_lin, recall_lin, thresholds_lin = precision_recall_curve(labels_l, probs_class_2)
    f1_scores_0 = 2*precision_lin*recall_lin / (precision_lin + recall_lin + 1e-10)
    idx_max_f1_0 = np.argmax(f1_scores_0)
    # gute parameter: 
    #python3 Task_2.py --stride 7 --anzahl_cluster 16 --iterationen 100

    # plt.figure()
    # plt.plot(recall_rbf, precision_rbf, label="rfb")
    # plt.plot(recall_rbf[idx_max_f1], precision_rbf[idx_max_f1], "r*", markersize=12, label="max F1 Score")
    # plt.plot(recall_lin, precision_lin, label="lin")
    # plt.plot(recall_lin[idx_max_f1_0], precision_lin[idx_max_f1_0], "r*", markersize=12, label="max F1 Score")
    # plt.xlabel("Recall")
    # plt.ylabel("Precision")
    # plt.title("Precision-Recall curve")
    # plt.legend()
    # plt.show()


    ###################################################################
    # METRICS FOR EVALUATION DATA
    ###################################################################


    labels, pred, prob = svm_predictor.svm_classification(dict_evaluation)
    labels_l, pred_l, prob_l = svm_predictor_lin.svm_classification(dict_evaluation)

    acc_rbf_eval = accuracy_score(labels, pred)
    print("Accuracy of the rbf SVM with Evaluation Data is based BoVW is: {:0.04f}".format(acc_rbf_eval))

    acc_lin = accuracy_score(labels_l, pred_l)
    print("Accuracy of the lin SVM with Evaluation Data is based BoVW is: {:0.04f}".format(acc_lin))

    # for i in prob:
    #      print(i.shape)


    probs_class_1 = []
    for prob in prob:
        probs_class_1.append(prob[0][1])

    probs_class_2 = []
    for prob in prob_l:
        probs_class_2.append(prob[0][1])

    precision_rbf, recall_rbf, thresholds_rbf = precision_recall_curve(labels, probs_class_1)
    f1_scores = 2*precision_rbf*recall_rbf / (precision_rbf + recall_rbf + 1e-10)
    idx_max_f1 = np.argmax(f1_scores)


    precision_lin, recall_lin, thresholds_lin = precision_recall_curve(labels_l, probs_class_2)
    f1_scores_0 = 2*precision_lin*recall_lin / (precision_lin + recall_lin + 1e-10)
    idx_max_f1_0 = np.argmax(f1_scores_0)
    # gute parameter: 
    #python3 Task_2.py --stride 7 --anzahl_cluster 16 --iterationen 100

    # plt.figure()
    # plt.plot(recall_rbf, precision_rbf, label="rfb")
    # plt.plot(recall_rbf[idx_max_f1], precision_rbf[idx_max_f1], "r*", markersize=12, label="max F1 Score")
    # plt.plot(recall_lin, precision_lin, label="lin")
    # plt.plot(recall_lin[idx_max_f1_0], precision_lin[idx_max_f1_0], "r*", markersize=12, label="max F1 Score")
    # plt.xlabel("Recall")
    # plt.ylabel("Precision")
    # plt.title("Precision-Recall curve")
    # plt.legend()
    # plt.show()

    ###################################################################
    # Test with Image 
    ###################################################################


    # with open ("files/Q2_BG_dict.pkl", "rb") as d: 
    #     spys = pickle.load(d)

    # img = spys["train"][2] 
    # #scaled_matrix = (img * 255).astype(np.uint8)

    # plt.figure()
    # plt.imshow(img)
    # plt.show()

    # pr = []

    # for i in range(len(spys["evaluation"])):
    #     curr = svm_predictor.classification(spys["evaluation"][i])
    #     pr.append(curr)

    # b = 0 
    # s = 0 

    # for i in range(len(pr)):
    #      s +=1         
    #      if pr[i] == "BG":
    #           b +=1
    
    # print("Background", b, "Gesamt", s)

    # print(acc_rbf_eval,acc_rbf_val )

    save_model = False

    if save_model:

        if acc_rbf_eval and acc_rbf_val > 0.65:

            pfad_zum_speichern = "Klassifikation_instan_new.pkl"
            with open(pfad_zum_speichern, "wb") as datei:
                pickle.dump(svm_predictor, datei)

    #svm_predictor.classification(img)

    sys.exit(1)

    # if len( dict_validation.keys() ) == 2:
    #     p, r, t = precision_recall_curve(np.array(label),scores[:,0] )
    #     f1 = 2*p*r/(p+r+0.0000000001)
    #     am = np.argmax( f1 )
    #     plt.figure()
    #     plt.plot( r, p )
    #     plt.plot( r[am], p[am], "r*" )
    #     plt.savefig("precisionrecall1.png")


if Task_1_2:
    print("test")
    
    background_lst = []
    x = np.random.choice(range(1000), 100, replace = False)

    for i in x: 
        background_lst.append(background["train"][i])

    sp_train_mlp = sweet_pepper["train"]
    bg_train_mlp = background_lst

    

    background_lst_eval = []
    x = np.random.choice(range(500), 50, replace = False)
    for i in x: 
        background_lst_eval.append(background["validation"][i])

    
    sp_val_mlp = sweet_pepper["validation"]
    bg_val_mlp = background_lst_eval

    print(len(sp_train_mlp), len(bg_train_mlp),"\n",len(sp_val_mlp), len(bg_val_mlp) )

    #train data 
    train_con = sp_train_mlp+bg_train_mlp
    
    #validation data 
    validation_con = sp_val_mlp+bg_val_mlp
    
    #validation labels
    validation_labels = [0]*len(sp_val_mlp) + [1]*len(bg_val_mlp)
    
    #train labels 
    train_labels = [0]*len(sp_train_mlp) + [1]*len(bg_train_mlp)

  
    pre_img = []

    for i in train_con: 
        pre_img.append(i.reshape(-1)) # 64x64x3 -> (12288,) -> (64*64*3)

    for i in range(len(pre_img)): 
         if i < 5: 
              print(pre_img[i].shape)

    val = []
    for i in validation_con:
         val.append(i.reshape(-1)) 
         
 
    clf = MLPClassifier(random_state=1, max_iter=300)
    clf.fit(pre_img,train_labels)

    pred = clf.predict(val)
    acc = accuracy_score(validation_labels, pred)
    print('Test accuracy of the MLP using color features is: {:0.04f}'.format(acc))


    print(np.unique(pred))



    ##### Test with images 

    with open ("files/Q2_BG_dict.pkl", "rb") as d: 
        spys = pickle.load(d)

    img = spys["train"][8] 
    scaled_matrix = (img * 255).astype(np.uint8)

    plt.figure()
    plt.imshow(scaled_matrix)
    plt.show()


    scaled_matrix_re = scaled_matrix.reshape(1,-1)
    print(scaled_matrix_re.shape)

    pred_ = clf.predict(scaled_matrix_re)


    for i in pred_:
        if i == 0:
             print("Sweet Pepper")
        if i == 1: 
             print("background") 
             








    





    

    




    







    

    








