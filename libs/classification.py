import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
import skimage.color as skcol
from skimage.transform import resize

from libs.covariance import Covariance # my covariance implementation 
from sklearn.mixture import GaussianMixture
from sklearn. metrics import accuracy_score, precision_recall_curve, precision_score, recall_score, f1_score, confusion_matrix as conf_mat 

"""

        ####### KMeans

"""

class K_Means:

    def __init__(self, n_clusters, iterations = 200):

        self.K = n_clusters
        self.imax = iterations

    def pick_initialise(self, X):
        number_pairs = self.K # store the number of clusters 
        random_indices = np.random.randint(0, len(X), size = number_pairs) # generate random indices in the range of the length of X 
        self.mean_vectors = X[random_indices] # pick random values as first Cluster Centers and store them in mean_vectors 

        return self.mean_vectors # return initial Cluser centers 
    
    def euklidische_distanz(self,a,b):
        
        a = np.array(a)
        b = np.array(b)

        diff = (a-b)**2
        sum_squre_diff = np.sum(diff, axis=1)
        dist = np.sqrt(sum_squre_diff)
        return dist
    
    def estep(self, X): 

        m = X.shape[0] # store in m the length of X (how may points in total exist!)
        res_x = np.zeros((m,self.K))# create an array n rows = length X, n col = number of clusters  

        for k in range(self.K): # iterate over the number of clusters
            res_x[:,k] = self.euklidische_distanz(X,self.mean_vectors[k]) # store each distance in res_x

        label = np.argmin(res_x, axis=1) # get the "label" and return it !! 

        return label 

    def mstep(self,X, label):
        
        for k in range(self.K):
            samples_for_k = X[np.argwhere(k == label)] # pick all samples, that fit in first iteration to cluster 0, in secound iteration t cluster 1 and so on ..... | store them in samples_for_k
            n_of_samples_for_k = float(len(samples_for_k)) # store the length of samples_for_k as float in n_of_samples_for_k
            self.mean_vectors[k] = np.sum(samples_for_k, axis=0)/n_of_samples_for_k # calculate for each cluster the new position ans actualiese mean_vectors
            self.mean_vectors[k] = np.squeeze(self.mean_vectors[k])
    
    def onestep(self, X ): 
        label = self.estep(X) # stores label in label 
        self.mstep(X,label) # uses label and pass them to mstep to get new centers !
    

    def predict(self, X):
        return self.estep(X) # returns the label after estep -> no calculation only returning
    

    def final_label(self, X):
        
        self.pick_initialise(X) # picks random initial Centers of X ! -> first INput of mean_vectors 

        for i in range(self.imax): # executes the onestep method imax times 
            self.onestep(X) # the entire calculation will be executed imax times 

        label = self.predict(X) # picks the labels after last iteration of onestep
        
        return label
    
    def label_after_each_step(self, X):

        self.pick_initialise(X)

        m = X.shape[0] # length of X -> how many entries has X 
        res_l = np.zeros((m,self.imax)) # create empty array for storing the label after each iteration

        for i in range(self.imax): # for each iteration in times of imax
            self.onestep(X) # the entire calculation will be executed imax times 
            res_l[:,i] = self.predict(X) # get the label after each iteration and store in res_l
        return res_l # return all labels 
    
    def center_after_each_iteration(self,X):

        n_center = self.K  # stores the number of clusters
        n_iter = self.imax # stores the number of iterations 
        n_dimensions = X.shape[1] # stores the dimension of the centroides

        res_c = np.zeros((n_iter,n_center,n_dimensions)) # create empty array to store the centroides after each iteration 

        self.pick_initialise(X) 

        for i in range(n_iter): 
            self.onestep(X) # update mean_vectors after each iteration 
            res_c[i,:,:] = self.mean_vectors # store mean_vectors after each iteration in res_c
            #print("res_c is here:", "\n",res_c)
        return res_c
    
    def center_after_last_iteration(self, X):
        center_positions = self.center_after_each_iteration(X)
        last_center_positions = center_positions[-1,:,:]
        return last_center_positions

class Distribution():

    def __init__(self, name): 
        self.name = name
        print(name) 
    def train(self,X): 
        print( "Update and train the model" )
    def log_likelihood(self,X):
        print("Return the log-likelihood")



'''

        ###### Gauß MultivariateGaussian

'''


class MultivariateGaussian(Distribution): 
    
    def __init__(self, name, mu =[], sigma=[]):
        super().__init__(name) # call the super class initialisation
        self.mu = mu # set mu 
        self.sigma = sigma # set sigma 
        if (not (self.mu ==  [])) and (not(self.sigma ==[])): 
            self.precalculation()  # in case you have sima and mu execute the method precalculation, that here still not defined is
    
    def train(self, X):

        self.sigma, self.mu = Covariance(X) # call the covariance function, that returns the final cov.matix and the mu and store them in attributes 
        self.precalculation() # call and update precalculation
   
    def precalculation(self): 
        
        n = len(self.mu) # dimensionen von X (Wie viele Merkmale gibt es?)
        self.inverse = np.linalg.inv(self.sigma) # get the inverse of sigma 

        const_1 = -(n/2*np.log(2*np.pi))
        const_2 =  -0.5 * np.linalg.slogdet( self.sigma )[1]
        self.constant = const_1 +const_2
   
    def log_likelihood(self, X):
        
        m = X.shape[0]
        log_like = np.zeros((m))
        residuen = X - self.mu

        for i in range(m): 
            log_like[i] = -((residuen[i,:]@ self.inverse @ residuen[i,:].T + self.constant)/2)
        
        return log_like
    



'''

        ###### Gauß MultiGMMs

'''



class MultiGMMs:
    
    def __init__(self, mixtures):

        self.mixtures = mixtures # wie viel Gaußverteilungen werden vermutet  
        self.models = {}         # speichere die ertselleten Gaußmodelle als Wörterbuch. Jede Verteilung ist benannt.


    def train(self, X):          # X wird als Wörterbuch erwartet. Zum Beispiel gelabelte daten.
        for k,v in X.items():
            self.models[k] = GaussianMixture(self.mixtures).fit(v) 
            #print(self.models.items())

    def predict(self, X): # X Eingabematrix
        
        scores = np.zeros((X.shape[0], len(self.models)))

        for i,(k,v) in enumerate(self.models.items()):
            print("Model",k,i)   # müsste die anzahl der Modele hochzählen 
            scores[:, i] = v.score_samples(X)    
        
        classification = np.argmax(scores, axis=1) # Gibt zurück, welche Verteilung die höchste Wahrscheinlichkeit hat als Index
        return classification.reshape((-1,1)), scores 


'''

        ###### Template Matching  System 

'''

class templatematch():
  def __init__( self, bovw ):
    self.bovw = bovw

  # Input: X as a dictionary of classes with a feature vector in each
  #       needs to be of the same requirements as the bovw classifier input to init
  # Will train a template (histogram) for each class.
  def fit( self, X ):
    self.templates = {}
    for k, v in X.items():
      h = self.bovw.predict( v )
      self.templates[k] = h / np.sum( h )

    # Hier wird ein Dictionary übergeben. Wenn man zum Beispiel zwei Kategorien hat, 
    # sagen wir zum Beispiel die Bilderkategorien plaid und irregular, kann man, wenn
    # man von jeder Kategorie 100 Bilder hat einen großen Feature Vector für jede Kategorie 
    # bilden! Dann kann man schauen, welche Kluster findet das zuvor trainierte Modell 
    # in jeder Kategorie! 
    # Final wird hier pro Karegorie ein Histogram gebildet -> in diesem Fall eins 
    # für plaid und eins für irregular

  # KL divergence member
  # Inputs are the template and the image histogram
  # output the kl score
  def KL_divergence( self, P, Q, eps=0.000001 ):
    lP = np.log2( P + eps )
    lQ = np.log2( Q + eps )
    kl = np.sum( P*(lP-lQ) )
    return kl

  # prediction per image.
  # X is an image feature vector
  # outputs the best score based on the templates.
  def predict( self, X ):
    # get the histogram of the input
    # print( X.shape )
    h = self.bovw.predict(X)
    h = h / np.sum(h)
    scores = np.zeros( (1, len( self.templates )) )
    for i, (k, t) in enumerate( self.templates.items() ):
      scores[0, i] = self.KL_divergence( t, h )
    return np.argmin( scores ), scores
  # hier werden jetzt aus X features pro bild entnommen! 
  # aus diesen Features wird auch ein Histogram gebildet!
  # scores = np.zeros( (1, len( self.templates )) ) -> hier wird ein horizontales array mit nullen gebildet. in diesem Fall 
  # haben wir zwei kategorien -> plaid und irreguale => len(self.templates) = 2 also sieht das resultierende 
  # array so aus [0,0]

  #   for i, (k, t) in enumerate( self.templates.items() ):
  #       scores[0, i] = self.KL_divergence( t, h )
  # Hier werden beide gespeicherten Templaates durchlaufen und dann wird die Konvergenz zwischen dem 
  # Histogram aus dem templates und dem Histogram (t) aus dem aktuellen Bild (h) gebildet! 
  # dies wird dann gespeichert an der stelle  scores[0, i]. Am ende stehen zwei 
  # werte in Scores und vom kleinsten wird der index mit np.argmin gepickt!
  # zürckgegeben werden einmal die scores und einmal die Indices der kleinsten Scores !  



class svm_classificator():

    def __init__(self,X, classifyer, bovw, feat_extractor):

        self.X = X
        self.classifyer = classifyer
        self.feat_extractor = feat_extractor 
        self.bovw = bovw
    
    # create histogramme 
    def get_histogrammes(self):

        erster_file = True

        self.labels_train = []
        for i, (k,v) in enumerate(self.X.items()):
            for f in v:
                self.labels_train.append(i)
                gray_im  = skcol.rgb2gray(f)
                feat = self.feat_extractor.extraction(gray_im)
                feat = self.bovw.predict(feat)
                #feat = feat.reshape((1, -1)) 
                if erster_file:
                    self.Y = feat
                    erster_file = False
                else:
                    self.Y = np.vstack((self.Y, feat))
        
        #print(self.Y.shape,len(self.labels_train))

    
    # train the svm 
    def svm_fit(self):

        self.classifyer.fit(self.Y, self.labels_train)
    
    # do eval 
    def svm_classification(self, XE):
        
        self.get_histogrammes()  
        self.svm_fit()

        ped_labels, pred_probs, eval_labels = [], [], []

        for i, (k,v) in enumerate(XE.items()):

            for f in v:

                eval_labels.append(i)
                gray_im  = skcol.rgb2gray(f)
                feat = self.feat_extractor.extraction(gray_im)
                feat = self.bovw.predict(feat)
                feat = feat.reshape((1, -1))

                p = self.classifyer.predict(feat)
                ped_labels.append(p)

                prob = self.classifyer.predict_proba(feat)
                pred_probs.append(prob)
        
        return eval_labels, ped_labels, pred_probs
    
    def classification(self,img):
        self.get_histogrammes()  
        self.svm_fit()

        if len(img.shape) == 3 and img.shape[2] == 4:
            img = img[:, :, :3]
        else: 
            img = img

        gray_im  = skcol.rgb2gray(img)
        feat = self.feat_extractor.extraction(gray_im)
        feat = self.bovw.predict(feat)
        feat = feat.reshape((1, -1))
        p = self.classifyer.predict(feat)

        if p == 0: 
            print("Sweetpepper")
        else:
            print("Background")

        if p == 0: 
            return "Sweetpepper"
        else: 
            return "BG"
        

    
class PixelKlassifikator(): 
    
    def __init__(self, model_veg, model_bg):

      
        self.model_veg = model_veg
        self.model_bg = model_bg 

    def Klassifikation(self, img): 
        
        # check for alpha channel, it it exsist -> delete 
        if len(img.shape) == 3 and img.shape[2] == 4:
            img = img[:, :, :3]  

        # check shape  -> if  its (N,3) continue else reshape 
        if len(img.shape) == 2 and img.shape[1] == 3:
            img = img
        else:
            img = img.reshape(-1, 3)
        
        # check range of current RGB 
        if np.min(img) >= 0 and np.max(img) <= 1:
            img = (img * 255).astype(np.uint8)
        else:
            img = img

        veg_mod = self.model_veg.log_likelihood(img)
        bag_mod = self.model_bg.log_likelihood(img)

        combined_array = np.column_stack((veg_mod, bag_mod))
        counts_1 = np.zeros(len(combined_array))
        for i in range(len(combined_array)): 
            if combined_array[i][0] > combined_array[i][1]: 
                counts_1[i] = 1
            else:
                counts_1[i] = 0
        
        img_rgb_reshape = img
        
        print("In this picture are {} % pixels of red sweetpepper vegetation.".format(round((sum(counts_1)/img_rgb_reshape.shape[0])*100)))
        return counts_1
    

class PixelKlassifikatorKNN():
    
    def __init__(self, model):

        self.model = model
    
    def Klassifikation(self, img):
        
        # check for alpha channel, it it exsist -> delete 
        if len(img.shape) == 3 and img.shape[2] == 4:
            img = img[:, :, :3]  

        # check shape  -> if  its (N,3) continue else reshape 
        if len(img.shape) == 2 and img.shape[1] == 3:
            img = img
        else:
            img = img.reshape(-1, 3)
        
        # check range of current RGB 
        if np.min(img) >= 0 and np.max(img) <= 1:
            img = (img * 255).astype(np.uint8)
        else:
            img = img
        
        pred_ = self.model.predict(img)

        d = 0 
        s = 0 

        for i in pred_:
            if i == 0: 
                d +=1
            if i == 1: 
                s +=1

        length = img.shape[0]
        print("In this image is {} percent red sweetpepper and {} percent background".format(round((s/length)*100,2),round((d/length)*100,2)))



class Multi_Segmentation():

    def __init__(self, model): 
        self.model = model
    
    def Klassifikation (self, img):

        # check for alpha channel, it it exsist -> delete 
        if len(img.shape) == 3 and img.shape[2] == 4:
            img = img[:, :, :3]  

        # check shape  -> if  its (N,3) continue else reshape 
        if len(img.shape) == 2 and img.shape[1] == 3:
            img = img
        else:
            img = img.reshape(-1, 3)
        
        # check range of current RGB 
        if np.min(img) >= 0 and np.max(img) <= 1:
            img = (img * 255).astype(np.uint8)
        else:
            img = img
        length = img.shape[0]
        cls, sc = self.model.predict(img)

        Background = 0 
        Red = 0 
        Yellow = 0 

        for i in cls:

            if i == 0: 
               Background +=1
            if i == 1:
                Red +=1
            if i == 2 : 
                Yellow +=1
        
        print("In this Image is {} percent red sweet pepper, {} percent yellow sweet pepper and {} percent background".format(round((Red/length)*100,2),round((Yellow/length)*100,2),round((Background/length)*100,2)))

      
class MLP_Klassifikator(): 

    def __init__(self, model):
         
        self.model = model 

    def classification(self,img):

        if len(img.shape) == 3 and img.shape[2] == 4:
            img = img[:, :, :3]

        if img.shape[0] == 64 and img.shape[1] == 64:
            img = img
        else: 
            img = resize(img, (64, 64, 3)) # mlp expect same size like train data 

        if np.max(img) > 1: 
            img = img/255

        img = img.reshape(1,-1)

        pred_ = self.model.predict(img)

        for i in pred_: 

            if i == 0:
                print("Sweet Pepper")
            if i == 1: 
                print("Background") 



        















        


    


