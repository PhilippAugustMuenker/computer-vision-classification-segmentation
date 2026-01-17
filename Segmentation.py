# Import 
import numpy as np 
import matplotlib.pyplot as plt 
import pickle
import sys
import argparse
import skimage.color as skcol
from sklearn. metrics import accuracy_score, precision_recall_curve, precision_score, recall_score, f1_score, confusion_matrix as conf_mat 
from sklearn.neighbors import KNeighborsClassifier
import time 
from contextlib import contextmanager

from libs.classification import MultivariateGaussian, PixelKlassifikator, MultiGMMs, Multi_Segmentation, PixelKlassifikatorKNN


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


parser = argparse.ArgumentParser(description="bestimmte Werte können festgelegt werden", add_help= True)
parser.add_argument("--run",action = "store", required= True )
flags = parser.parse_args()

if flags.run == "Task_1_1":
     Task_1_1 = True
else:
     Task_1_1 = False 
     
if flags.run == "Task_1_2":
      Task_1_2 = True
else: Task_1_2 = False 
     
if flags.run == "Task_1_3":
      Task_1_3 = True
else: Task_1_3 = False 




########################################################################
########    LOAD THE PICKLE
########################################################################


# Load data from Pickle
with open ("files/Q1_BG_dict.pkl", "rb") as d: 
    background = pickle.load(d) # background 

with open ("files/Q1_Red_dict.pkl", "rb") as d: 
    red_sweet = pickle.load(d) # red sweet pepper

# Data to test !! 
with open("files/Q2_SP_dict.pkl", "rb") as bg: 
        sweet_pepper= pickle.load(bg)


########################################################################
########    TASK1   TASK1   TASK1 
########################################################################


if Task_1_1: 
     


    # Create train, validation and test data 

    # Train Data
    train_background = background["train"]
    train_sweet_red_pepper = red_sweet["train"]

    # Validation Data
    x_val = np.vstack((background["validation"], red_sweet["validation"]))
    labels_val = np.concatenate([np.zeros(len(background["validation"])), np.ones(len(red_sweet["validation"]))])

    # Test Data 
    x_test = np.vstack((background["evaluation"], red_sweet["evaluation"]))
    leables_test = np.concatenate([np.zeros(len(background["evaluation"])), np.ones(len(red_sweet["evaluation"]))])


    ## Create Instances
    model_red_sweet_pepper = MultivariateGaussian("GaußRedSweetPepper")
    model_background = MultivariateGaussian("GaußBackground")

    ## Train Instances with RGB Features, measure time with context manager 
    with timing():
        model_red_sweet_pepper.train(train_sweet_red_pepper) 
        model_background.train(train_background)
    

    # test with vaidation data 
    loglike_sweet_pepper = model_red_sweet_pepper.log_likelihood(x_val)
    loglike_background = model_background.log_likelihood(x_val)

    ## Metrics 

    classes_val = np.zeros_like(labels_val) # empty array like labels 

    for i in range(len(loglike_sweet_pepper)):
        if loglike_sweet_pepper[i] > loglike_background[i]: # if loglike sweet pepper is bigger set 1 else 0 
            classes_val[i] = 1
        else: 
            classes_val[i] = 0
    
    # accuracy, precision, recall, f1score
    accuracy = accuracy_score(labels_val, classes_val) # accuracy 
    precision = precision_score(labels_val, classes_val) # precision
    recall = recall_score(labels_val, classes_val) # recall 
    f1score = f1_score(labels_val, classes_val)

    # print accuracy, precision, recall, f1score for vaildation data 
    print("The Accuracy, Precision, Recall and F1Score for VALIDATION DATA ")
    print("The accuracy is  | {}".format(accuracy),"\n",
          "The precision is | {}".format(precision),"\n",
          "The recall is    | {}".format(recall), "\n",
          "The f1_score is  | {}".format(f1score))
    
    # claculate the diffs betweet loglike_sweet_pepper and loglike_background
    diffs = loglike_sweet_pepper - loglike_background

    curve = False

    if curve:
        p, r, t = precision_recall_curve(labels_val, diffs)
        f1 = 2*p*r/(p+r+0.0000000001)
        am = np.argmax(f1)
        plt.figure()
        plt.plot(r,p, label="Precision-Recall Curve")
        plt.plot(r[am],p[am],"r*", label="Best F1 Score")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.legend()
        plt.title("Precision-Recall Curve MVG Validation Data")
        plt.tight_layout()
        plt.savefig("precisionrecall_MVG_Validationdata.png")
        plt.show()
        
    
    
    ########################################################################
    #######     WITH TESTDATA
    ########################################################################
    

    # test with vaidation data 
    loglike_sweet_pepper = model_red_sweet_pepper.log_likelihood(x_test)
    loglike_background = model_background.log_likelihood(x_test)

    ## Metrics 

    classes_val = np.zeros_like(leables_test) # empty array like labels 

    for i in range(len(loglike_sweet_pepper)):
        if loglike_sweet_pepper[i] > loglike_background[i]: # if loglike sweet pepper is bigger set 1 else 0 
            classes_val[i] = 1
        else: 
            classes_val[i] = 0
    
    # accuracy, precision, recall, f1score
    accuracy = accuracy_score(leables_test, classes_val) # accuracy 
    precision = precision_score(leables_test, classes_val) # precision
    recall = recall_score(leables_test, classes_val) # recall 
    f1score = f1_score(leables_test, classes_val)

    # print accuracy, precision, recall, f1score for vaildation data 
    print("The Accuracy, Precision, Recall and F1Score for TEST DATA ")
    print("The accuracy is  | {}".format(accuracy),"\n",
          "The precision is | {}".format(precision),"\n",
          "The recall is    | {}".format(recall), "\n",
          "The f1_score is  | {}".format(f1score))
    
    #Precision Recall Curve

    # claculate the diffs betweet loglike_sweet_pepper and loglike_background
    diffs = loglike_sweet_pepper - loglike_background
    curve = False
    if curve:
        p, r, t = precision_recall_curve(leables_test, diffs)
        f1 = 2*p*r/(p+r+0.0000000001)
        am = np.argmax(f1)
        plt.figure()
        plt.plot(r,p, label="Precision-Recall Curve")
        plt.plot(r[am],p[am],"r*", label="Best F1 Score")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve MVG Testdata")
        plt.legend()
        plt.tight_layout()
        plt.savefig("precisionrecall_MVG_Testdata.png")
        plt.show()
    

    ########################################################################
    #######   USE PixelKlassifikator() 
    ########################################################################
    
    img = sweet_pepper["train"][78]

    show_img = False

    if show_img:
        plt.figure()
        plt.imshow(img)
        plt.show() 

    # convert image back in range of [0,255] 
    rgb_image = (img * 255).astype(np.uint8)

    #create instance from class PixelKlassifikator
    segmentation = PixelKlassifikator(model_red_sweet_pepper,model_background)
    segmentation.Klassifikation(rgb_image)

    #save the trained model 
    
    save_mod = False  

    if save_mod:
    
        Klassifikator = PixelKlassifikator(model_veg= model_red_sweet_pepper, model_bg=model_background)
        save = "Segmenation_Red_Sweet_Pepper.pkl"
        with open(save, "wb") as file:
            pickle.dump(Klassifikator, file)


########################################################################
#######   TASK 2    TASK 2  TASK 2  TASK 2  
########################################################################


if Task_1_2:


    # Train Data
    Train_Data = np.vstack((background["train"],red_sweet["train"]))
    Train_Labels = np.concatenate([np.zeros(len(background["train"])), np.ones(len(red_sweet["train"]))])

    # Validation Data 
    Validation_Data = np.vstack((background["validation"], red_sweet["validation"]))  
    Validation_Labels = np.concatenate([np.zeros(len(background["validation"])), np.ones(len(red_sweet["validation"]))])

    # Test Data 
    Test_Data = np.vstack((background["evaluation"], red_sweet["evaluation"]))  
    Test_Labels = np.concatenate([np.zeros(len(background["evaluation"])), np.ones(len(red_sweet["evaluation"]))])


    # create Instance from KNeighborsClassifier()
    knn = KNeighborsClassifier(n_neighbors=10)

    #train the model and measure the time 

    with timing():
       knn.fit(Train_Data, Train_Labels)  # train the model 
    
    # Predict 
    pred = knn.predict(Validation_Data)
    pred_proba = knn.predict_proba(Validation_Data) # get probability 


    accuracy = accuracy_score(Validation_Labels, pred) # accuracy 
    precision = precision_score(Validation_Labels, pred) # precision
    recall = recall_score(Validation_Labels, pred) # recall 
    f1score = f1_score(Validation_Labels, pred) # f1score
    
    print("The Accuracy is:{}".format(round(accuracy,3)))

    print("The Accuracy, Precision, Recall and F1Score for VALIDATION DATA with KNN")
    print("The accuracy is  | {}".format(accuracy),"\n",
          "The precision is | {}".format(precision),"\n",
          "The recall is    | {}".format(recall), "\n",
          "The f1_score is  | {}".format(f1score))
    
    curve = False

    if curve:
        p, r, t = precision_recall_curve(Validation_Labels, pred_proba[:, 1])
        f1 = 2*p*r/(p+r+0.0000000001)
        am = np.argmax(f1)
        plt.figure()
        plt.plot(r,p, label="Precision-Recall Curve")
        plt.plot(r[am],p[am],"r*", label="Best F1 Score")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve KNN Validation Data")
        plt.legend()
        plt.tight_layout()
        plt.savefig("precisionrecall_KNN_Validation_Data.png")
        plt.show()

    ########################################################################
    #######     WITH TESTDATA
    ########################################################################
    
    pred = knn.predict(Test_Data)
    pred_proba = knn.predict_proba(Test_Data) # get probability 


    accuracy = accuracy_score(Test_Labels, pred) # accuracy 
    precision = precision_score(Test_Labels, pred) # precision
    recall = recall_score(Test_Labels, pred) # recall 
    f1score = f1_score(Test_Labels, pred) # f1score
    
    print("The Accuracy is:{}".format(round(accuracy,3)))

    print("The Accuracy, Precision, Recall and F1Score for VALIDATION DATA with KNN")
    print("The accuracy is  | {}".format(accuracy),"\n",
          "The precision is | {}".format(precision),"\n",
          "The recall is    | {}".format(recall), "\n",
          "The f1_score is  | {}".format(f1score))
    
    curve = False

    if curve:
        p, r, t = precision_recall_curve(Test_Labels, pred_proba[:, 1])
        f1 = 2*p*r/(p+r+0.0000000001)
        am = np.argmax(f1)
        plt.figure()
        plt.plot(r,p, label="Precision-Recall Curve")
        plt.plot(r[am],p[am],"r*", label="Best F1 Score")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("Precision-Recall Curve KNN Test Data")
        plt.legend()
        plt.tight_layout()
        plt.savefig("precisionrecall_KNN_Test_Data.png")
        plt.show()

    
    ########################################################################
    #######   USE PixelKlassifikatorKNN()
    ########################################################################
    
    img = (sweet_pepper["train"][2] * 255).astype(np.uint8)

    show_img = False

    if show_img:
        plt.figure()
        plt.imshow(img)
        plt.show() 

    KNN_Model = PixelKlassifikatorKNN(knn) # give the trained model 
    KNN_Model.Klassifikation(img) # give single Image 


    #save the trained model 
    
    save_mod = False  

    if save_mod:
    
        KNN_Model = PixelKlassifikatorKNN(knn)
        save = "Segmenation_Red_Sweet_Pepper_KNN.pkl"
        with open(save, "wb") as file:
            pickle.dump(KNN_Model, file)


########################################################################
#######   TASK 3    TASK 3  TASK 3  TASK 3 
########################################################################



if Task_1_3: 
    ## Load data 

    # load the yellow data 
    with open ("files/Q1_Yellow_dict.pkl", "rb") as d: 
        yellow_sweet = pickle.load(d)

    ########################################################################
    ## Train, Validation, Test  DATA
    
    # Dict for train data 
    Xt = {"background": background["train"],"red_sweet": red_sweet["train"],"yellow_sweet": yellow_sweet["train"]}
    

    # Validation Data 
    x_val_y_r = np.vstack((background["validation"], red_sweet["validation"],yellow_sweet["validation"]))
    labels_val_y_r = np.concatenate([np.zeros(len(background["validation"])), np.ones(len(red_sweet["validation"])),np.ones(len(yellow_sweet["validation"]))*2])
    labels_val_y_r_r = labels_val_y_r.reshape(-1,1)

    # Test Data 
    x_test_y_r = np.vstack((background["evaluation"], red_sweet["evaluation"],yellow_sweet["evaluation"]))
    leables_test_y_r = np.concatenate([np.zeros(len(background["evaluation"])), np.ones(len(red_sweet["evaluation"])), np.ones(len(yellow_sweet["evaluation"]))*2])
    leables_test_y_r_r = leables_test_y_r.reshape(-1,1)


    # create Instance from MultiGMMs class
    gmm = MultiGMMs(10)

    #train the Instance and measure time 
    with timing():
        gmm.train(Xt)
    
    #prediction 
    cls, sc = gmm.predict(x_val_y_r) # save classes and scores 
    
    confusion=False

    if confusion:
        cm = conf_mat( labels_val_y_r_r, cls, normalize='true' )
        np.set_printoptions(suppress=True)
        print(cm)
    
        # Metrics
        accuracy = accuracy_score(labels_val_y_r_r, cls) # accuracy 
        precision = precision_score(labels_val_y_r_r, cls, average=None) # precision
        recall = recall_score(labels_val_y_r_r, cls, average=None) # recall 
        f1score = f1_score(labels_val_y_r_r, cls, average=None) # f1score
        
        print("The Accuracy is:{}".format(round(accuracy,3)))

        print("The Accuracy, Precision, Recall and F1Score for VALIDATION DATA with GMM")
        print("The accuracy is  | {}".format(accuracy),"\n",
            "The precision is | {}".format(precision),"\n",
            "The recall is    | {}".format(recall), "\n",
            "The f1_score is  | {}".format(f1score))

    
    

    ########################################################################
    #######     WITH TESTDATA
    ########################################################################
    

    cls, sc = gmm.predict(x_test_y_r) # save classes and scores 
    
    confusion=True

    if confusion:
        cm = conf_mat( leables_test_y_r_r, cls, normalize='true' )
        np.set_printoptions(suppress=True)
        print(cm)
    
        accuracy = accuracy_score(leables_test_y_r_r, cls) # accuracy 
        precision = precision_score(leables_test_y_r_r, cls,average=None) # precision
        recall = recall_score(leables_test_y_r_r, cls, average=None) # recall 
        f1score = f1_score(leables_test_y_r_r, cls, average=None) # f1score
        
        print("The Accuracy is:{}".format(round(accuracy,3)))

        print("The Accuracy, Precision, Recall and F1Score for TEST DATA with GMM")
        print("The accuracy is  | {}".format(accuracy),"\n",
            "The precision is | {}".format(precision),"\n",
            "The recall is    | {}".format(recall), "\n",
            "The f1_score is  | {}".format(f1score))



    ########################################################################
    #######   USE  Multi_Segmentation()
    ########################################################################
    
    img = sweet_pepper["validation"][45] 
    scaled_matrix = (img * 255).astype(np.uint8)

    show_img = True

    if show_img:
        plt.figure()
        plt.imshow(img)
        plt.show()

    
    classifyer = Multi_Segmentation(gmm)

    classifyer.Klassifikation(scaled_matrix)


    save_mod = False
    
    if save_mod:
    
        classifyer = Multi_Segmentation(gmm)
        save = "Multi_Segmentation.pkl"
        with open(save, "wb") as file:
            pickle.dump(classifyer, file)

    
    

    
    

 
  

    


    



        
    


    


        



    



    




     
     


    

