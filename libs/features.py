import numpy as np 
from scipy.fftpack import dct
from libs.classification import K_Means
import skimage.color as skcol
from sklearn import svm

# D2DCT 

class DCT_transform():  # feature extraction  

    def __init__(self):
        self.pattern =  np.array([[0,0],[1,0], [0,1], [0,2], [1,1], [2,0], [3,0], [2,1], [1,2], [0,3], [0,4], [1,3], [2,2], [3,1], [4,0] ])
        #print("This transform will retain", len(self.pattern), "coefficients")  

    def transform (self, img_block): 
    
        coeff = dct(dct(img_block, axis=0), axis=1) # speicher alle 81 coeffizienten in coeff 
        feature_vector = coeff[self.pattern[:,0], self.pattern[:,1]] # speicher in dem oben festgelegten Muster die ersten 15 coeffizienten in der varibale feature_vector 
        return feature_vector # gebe die ersten 15 Coeffizienten zurück. 


# Sliding Windows 

class SlidingWindows():

    def __init__(self, feature_extraction, stride): 
  
        self.fetaure_extractor = feature_extraction # hier wird als extractor die DCT Methode genutzt von Oben 
        self.size = 4     # 2*w +1 2*4 +1 = 9 -> 9x9 pixel  
        self.stride = stride # wie viel pixel wird der 9x9 block nach jeder iteration verschoben

    def extraction(self, img): # image als input 

        H,B = img.shape        # shape speichern 
        list_of_features = []  # hier kommen nach jeder iteration die 15 coeffizienten rein 

        for i in range(self.size, H - self.size+1,self.stride): 
            for j in range(self.size, B - self.size+1,self.stride):
                window = img[i-self.size: i + self.size+1, j - self.size: j + self.size+1]       
                current_feature = self.fetaure_extractor.transform(window) # extrahiere die 15 features für das aktuelle fenster 
                list_of_features.append(current_feature) # speichere die aktuellen 15 features in list_of_features
        
        X = np.array(list_of_features) # konvertiere list_of_features in ein np. array 
        return X # gebe das array zurück


# get  2d dct features 

class DCTFeatureExtractor():
   
    def __init__(self, stride): 
        self.stride = stride

    def full_features(self,X): 
       
        dct_extraction = DCT_transform()
        sliding_window_extraction = SlidingWindows(dct_extraction,stride = self.stride)
        
        first_eval = True 
        for k,v in X.items(): 
           for i in v:
            gray_im  = skcol.rgb2gray(i)
            res = sliding_window_extraction.extraction(gray_im)
            if first_eval:
               fullvec =  res
               first_eval = False
            else:
               fullvec =  np.vstack((fullvec,res ))
        return fullvec
    
    def class_features(self, X):
        dct_extraction = DCT_transform()
        sliding_window_extraction = SlidingWindows(dct_extraction,stride = self.stride)
        
        classvec = {}
        for k,v in X.items():
           fist_eval = True
           for i in v:
              gray_im = skcol.rgb2gray(i)
              res = sliding_window_extraction.extraction(gray_im)

              if fist_eval:
                 classvec[k] = res
                 fist_eval = False
              else:
                classvec[k] = np.vstack((classvec[k], res))
        return  classvec

# back of visual words  

class BoVW():
  def __init__(self, num_clusters, iterations): # iterations, clusters 
    self.num_clusters = num_clusters
    self.iter = iterations

  def fit(self,X):
    self.kmeans = K_Means(n_clusters= self.num_clusters, iterations=self.iter)
    self.kmeans.center_after_last_iteration(X)
  def predict(self,X):
    fv = self.kmeans.predict(X)
    h, _ = np.histogram( fv, bins=self.num_clusters )
    return h
 