import numpy as np 


def Covariance(data): 

    data = np.array(data) # convert input to np.array
    number_dimenstions_n = data.shape[1] # get dimensions 
    number_of_samples= data.shape[0]  # number of samples 

    #print("Input","\n", data) # print out the data 

    diff_matix = np.zeros((number_of_samples, number_dimenstions_n)) # create a variable to store each difference
    #means_ = np.array(np.mean(data, axis=0))  # calculate the mean 
    #print('Current means:',"\n", means_)  # print the mean 

    df_means = np.zeros(data.shape[1])
    df_means = np.reshape(df_means,(1,-1))

    for i in range(data.shape[1]):
        m= 0
        for j in range(len(data[:,0])):
            m += data[:,i][j]
            df_means[:,i] = m/ data.shape[0]

    final_means = []
    for i in df_means:
        for j in i:
            final_means.append(j)
    
        # calculate the diff matrix 
    for i in range(number_dimenstions_n): 
        for j in range(number_of_samples):

            diff_matix[j][i] = data[j][i] - final_means[i] 
        # print the diff matrix 
    #print("Diff Matrix:","\n",diff_matix)

    # create final covariance matrix in shape of dimensions of diff_matrix 
    storage_ = np.zeros((diff_matix.shape[1],diff_matix.shape[1]))
    #print("Here you can see the final form for the covariance matrix with zeros as placeholders ","\n",storage_)
    for k in range(diff_matix.shape[0]):
        for i in range(diff_matix.shape[1]):
            for j in range(diff_matix.shape[1]):
                storage_[i][j] += diff_matix[k,i]* diff_matix[k,j]
                
                # print("before br:","k is:",k , "i is:",i, "j is:", j,"\n",storage_)
                # print("DiffMX[k][i]:","\n",diff_matix[k][i],"\n","DiffMX[k][j]:","\n",diff_matix[k][j] )
                
    # calculate the product of each differences and devide after 
    
    storage_ /= diff_matix.shape[0]
    #print('Here is the final matrix:',"\n",storage_) # print the final covariance matrix 
    
    # reshape the mean 
    muu = np.reshape(final_means, (1,number_dimenstions_n))
    # return the final covaricance matix and the mean 
    return storage_, muu