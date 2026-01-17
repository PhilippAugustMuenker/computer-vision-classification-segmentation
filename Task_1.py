import numpy as np 
import matplotlib.pyplot as plt 
import pickle
import sys
import argparse
import skimage.color as skcol
from sklearn. metrics import accuracy_score, precision_recall_curve, precision_score, recall_score, f1_score, confusion_matrix as conf_mat 
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
import time 
from contextlib import contextmanager
from libs.classification import MultivariateGaussian, PixelKlassifikator, MultiGMMs, Multi_Segmentation, PixelKlassifikatorKNN



@contextmanager
def timing():
    start = time.time()
    yield
    end = time.time()
    print("To train this models it needs {} secound!".format(round(end-start,2)))

parser = argparse.ArgumentParser(description="bestimmte Werte können festgelegt werden", add_help= True)
parser.add_argument("--Ausfuehrung",action = "store", required= True )
parser.add_argument("--versteckte_schichten", nargs='+', type=int, default=[256])
parser.add_argument("--epochen", action='store', type=int, default=10 )
flags = parser.parse_args()



if flags.Ausfuehrung == "Task_1_1":
     Task_1_1 = True
else:
     Task_1_1 = False 
     
if flags.Ausfuehrung == "Task_1_2":
      Task_1_2 = True
else: Task_1_2 = False 
     
if flags.Ausfuehrung == "Task_1_3":
      Task_1_3 = True
else: Task_1_3 = False 

if flags.Ausfuehrung == "Task_1_4":
    Task_1_4 = True
else: Task_1_4 = False


########################################################################
## Load data 


with open ("files/Q1_BG_dict.pkl", "rb") as d: 
    background = pickle.load(d)

with open ("files/Q1_Red_dict.pkl", "rb") as d: 
    red_sweet = pickle.load(d)


########################################################################
## Train, Validation, Test  DATA


# Train Data
train_background = background["train"]
train_sweet_red_pepper = red_sweet["train"]

# Validation Data
x_val = np.vstack((background["validation"], red_sweet["validation"]))
labels_val = np.concatenate([np.zeros(len(background["validation"])), np.ones(len(red_sweet["validation"]))])

# Test Data 
x_test = np.vstack((background["evaluation"], red_sweet["evaluation"]))
leables_test = np.concatenate([np.zeros(len(background["evaluation"])), np.ones(len(red_sweet["evaluation"]))])


########################################################################
## SEGMENTATION 1 Red Sweetpepper VS. Background 


if Task_1_1: 
      
    ## Create Instances

    model_red_sweet_pepper = MultivariateGaussian("GaußRedSweetPepper")
    model_background = MultivariateGaussian("GaußBackground")


    ## Train Instances with RGB Features 
    with timing():
        model_red_sweet_pepper.train(train_sweet_red_pepper) 
        model_background.train(train_background)

    # start = time.time()
    
    # print("To train this models it needs {} secound!".format(round(time.time()-start,2)))

    ## Prediction

    loglike_sweet_pepper = model_red_sweet_pepper.log_likelihood(x_val)
    loglike_background = model_background.log_likelihood(x_val)

    ## Metrics 

    classes_val = np.zeros_like(labels_val) # empty array like labels 

    for i in range(len(loglike_sweet_pepper)):
        if loglike_sweet_pepper[i] > loglike_background[i]:
            classes_val[i] = 1
        else: 
            classes_val[i] = 0
    
    accuracy = accuracy_score(labels_val, classes_val) # accuracy 
    precision = precision_score(labels_val, classes_val) # precision
    recall = recall_score(labels_val, classes_val) # recall 
    f1score = f1_score(labels_val, classes_val)

    print("The accuracy is  | {}".format(accuracy),"\n",
          "The precision is | {}".format(precision),"\n",
          "The recall is    | {}".format(recall), "\n",
          "The f1_score is  | {}".format(f1score))
    
    
    diffs = loglike_sweet_pepper - loglike_background

    p, r, t = precision_recall_curve(labels_val, diffs)
    f1 = 2*p*r/(p+r+0.0000000001)
    am = np.argmax( f1 )
    # plt.figure()
    # plt.plot(r,p)
    # plt.plot(r[am],p[am],"r*")
    # plt.show()
    # plt.savefig("precisionrecall1_MVG.png")

    ########################################################################
    ## SEGMENTATION IMAGE


    #load an image from pickle 

    with open("files/Q2_SP_dict.pkl", "rb") as bg: 
        sweet_pepper= pickle.load(bg)
    
    img = sweet_pepper["train"][78]

    plt.figure()
    plt.imshow(img)
    plt.show()

    # convert back to rgb 
    rgb_image = (img * 255).astype(np.uint8)
    #print(rgb_image.shape)
    img_rgb_reshape = rgb_image.reshape(-1,3)
    #print(img_rgb_reshape.shape)

    segmentation = PixelKlassifikator(model_red_sweet_pepper,model_background)
    #Klifikator = PixelKlassifikator(model_veg= model_red_sweet_pepper, model_bg=model_background)
    segmentation.Klassifikation(img_rgb_reshape)
    Klassifikator = PixelKlassifikator(model_veg= model_red_sweet_pepper, model_bg=model_background)
    
    ##modell speichen 
    # pfad_zum_speichern = "segmentation_instanz.pkl"
    # with open(pfad_zum_speichern, "wb") as datei:
    #     pickle.dump(Klassifikator, datei)





if Task_1_2:
     
    ########################################################################
    ## Data Preprocessing
    ## Train, Validation DATA


    Xt = np.vstack((background["train"],red_sweet["train"] ))
    train_labels = np.concatenate([np.zeros(len(background["train"])), np.ones(len(red_sweet["train"]))])

    X_eval = np.vstack((background["validation"], red_sweet["validation"]))  
    eval_labels = np.concatenate([np.zeros(len(background["validation"])), np.ones(len(red_sweet["validation"]))])  # Validierungsetiketten

    # Normalization 
    Xt_norm = Xt / 255
    X_eval_norm=  X_eval /255


    # Set Flags 
    hidden_layers = flags.versteckte_schichten + [3]
    epochen = flags.epochen
    
    # create Instance 
                                                          # sigmoid 
    clf = MLPClassifier(hidden_layer_sizes=hidden_layers, activation="logistic", solver='adam', random_state=1, max_iter=10, warm_start=True)
    

    # Train Classifier RGB normalized 

    start = time.time()
    for i in range(flags.epochen): 
        clf.fit(Xt_norm,train_labels)
    print("Train this model needs {} secounds".format(round(time.time()-start,2)))

    pred = clf.predict(X_eval_norm) 

    # Metrics 

    acc = accuracy_score(eval_labels, pred)
    print('Test accuracy of the MLP using color features is: {:0.04f}'.format(acc))

    p, r, t = precision_recall_curve(eval_labels,pred)
    f1 = 2*p*r/(p+r+0.0000000001)
    am = np.argmax( f1 )
    # plt.figure()
    # plt.plot(r,p)
    # plt.plot(r[am],p[am],"r*")
    #plt.show()
    #plt.savefig("precisionrecall1_MLP.png")

    ## Test on image 

    with open ("files/Q2_SP_dict.pkl", "rb") as d: 
        spys = pickle.load(d)


    img = spys["train"][2]
    reshape_img = img.reshape(-1,3) # (64,64,3) -> (4096, 3)

    plt.figure()
    plt.imshow(img)
    plt.show()  

    pred_im = clf.predict(reshape_img)
    print("In this picture are {} % pixels of red sweetpepper vegetation.".format(round((sum(pred_im)/reshape_img.shape[0])*100)))



if Task_1_3:
    
    ## Load data 

    # load the yellow data 
    with open ("files/Q1_Yellow_dict.pkl", "rb") as d: 
        yellow_sweet = pickle.load(d)
    

    ########################################################################
    ## Train, Validation, Test  DATA
    
    # Train Data
  
    train_sweet_yellow_pepper = yellow_sweet["train"]
      
    # Validation Data 
    x_val_y_r = np.vstack((background["validation"], red_sweet["validation"],yellow_sweet["validation"]))
    labels_val_y_r = np.concatenate([np.zeros(len(background["validation"])), np.ones(len(red_sweet["validation"])),np.ones(len(yellow_sweet["validation"]))*2])

    # Test Data 
    x_test_y_r = np.vstack((background["evaluation"], red_sweet["evaluation"],yellow_sweet["evaluation"]))
    leables_test_y_r = np.concatenate([np.zeros(len(background["evaluation"])), np.ones(len(red_sweet["evaluation"])), np.ones(len(yellow_sweet["evaluation"]))*2])

    print(len(background["evaluation"]),len(red_sweet["evaluation"]), len(yellow_sweet["evaluation"]) )
    print(len(leables_test_y_r))


    #train data 
    Xt = {"background": background["train"],"red_sweet": red_sweet["train"],"yellow_sweet": yellow_sweet["train"]}
    Xe = np.vstack((background["validation"], red_sweet["validation"],yellow_sweet["validation"]))
    
    for k,v in Xt.items(): 
        print("Xt", k, v.shape)
    
    print(Xe.shape)
    labels_val_y_r_r = labels_val_y_r.reshape(-1,1)
   

    
    
    # gmm = MultiGMMs(10)
    # gmm.train(Xt)
    # print(len(gmm.models))
    # cls, sc = gmm.predict(Xe)
    # print(sc.shape)
    # #sys.exit(1)
    # cm = conf_mat( labels_val_y_r_r, cls, normalize='true' )
    # np.set_printoptions(suppress=True)
    # print(cm)





    with open ("files/Q2_SP_dict.pkl", "rb") as d: 
        spys = pickle.load(d)
    

    gmm = MultiGMMs(5)
    
    with timing():
        gmm.train(Xt)

    img = spys["train"][19] 
    scaled_matrix = (img * 255).astype(np.uint8)
    
    plt.figure()
    plt.imshow(img)
    plt.show()

    classifyer = Multi_Segmentation(gmm)

    classifyer.Klassifikation(scaled_matrix)




if Task_1_4:

    print("test")
    Xt = np.vstack((background["train"],red_sweet["train"]))
    train_labels = np.concatenate([np.zeros(len(background["train"])), np.ones(len(red_sweet["train"]))])

    X_eval = np.vstack((background["validation"], red_sweet["validation"]))  
    eval_labels = np.concatenate([np.zeros(len(background["validation"])), np.ones(len(red_sweet["validation"]))])


    

    knn = KNeighborsClassifier(n_neighbors=15)
    knn.fit(Xt, train_labels)  # train the model 
    pred = knn.predict(X_eval)
    pred_proba = knn.predict_proba(X_eval)

    acc = accuracy_score(eval_labels, pred)

    print('Test accuracy of the KNN using color features is: {:0.04f}'.format(acc))





    precision, recall, thresholds = precision_recall_curve(eval_labels, pred_proba[:, 1])

    # Plotte die Precision-Recall-Kurve
    plt.figure()
    plt.plot(recall, precision, color='b', lw=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.grid(True)
    plt.show()






    with open ("files/Q2_SP_dict.pkl", "rb") as d: 
        spys = pickle.load(d)

    img = spys["train"][2] 
    scaled_matrix = (img * 255).astype(np.uint8)

    plt.figure()
    plt.imshow(scaled_matrix)
    plt.show()


    scaled_matrix_re = scaled_matrix.reshape(-1,3)
    pred_ = knn.predict(scaled_matrix_re)
    

    d = 0 
    s = 0 

    for i in pred_:
        if i == 0: 
            d +=1
        if i == 1: 
            s +=1

    length = scaled_matrix_re.shape[0]

    print("In this image is {} percent red sweetpepper and {} percent background".format(round((s/length)*100,2),round((d/length)*100,2)))


    

    mod = PixelKlassifikatorKNN(knn)
    print("mit klasse")
    mod.Klassifikation(scaled_matrix_re)
















   









   

    




    #print(np.unique(leables_test_y_r))





    

sys.exit(1)


     




    

    









    







