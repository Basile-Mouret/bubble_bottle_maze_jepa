
import torch
import torch.nn as nn


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print( 'device=', device)   





class Decoder(nn.Module):
    def __init__(self, Latent_dim=32, Action_dim=2, Tilt_dim=2):
        super(Decoder, self).__init__()
        self.Latent_dim = Latent_dim
        self.cnn = nn.Sequential(
            nn.Unflatten(1, (256, 2, 2)),
            
            # (b,256,2,2) -> (b,128,4,4)
            nn.ConvTranspose2d(256, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 128),
            
            # (b,128,4,4) -> (b,64,8,8)
            nn.ConvTranspose2d(128, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 64),
            
            # (b,64,8,8) -> (b,32,16,16)
            nn.ConvTranspose2d(64, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 32),
            
            # (b,32,16,16) -> (b,16,32,32)
            nn.ConvTranspose2d(32, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 16),
            
            # (b,16,32,32) -> (b,12,64,64)
            nn.ConvTranspose2d(16, 12, kernel_size=3, stride=2, padding=1),
            nn.ReLU(True),
            nn.GroupNorm(4, 12),
            
            # (b,12,64,64) -> (b,3,130,130)
            nn.ConvTranspose2d(12, 3, kernel_size=4, stride=2, padding=0),
            nn.Sigmoid()
        )


def train_model(x_input, model, num_epochs=100):
    # x_input = [(image1,embedding1), (image2,embedding2), ...]
    batch_size_train = 64
    train_loader = torch.utils.data.DataLoader(x_input, batch_size=batch_size_train, shuffle=True )
    #train_loader = torch.utils.data.DataLoader(mnist_trainset,   batch_size=batch_size_train, shuffle=True )
    #test_loader = torch.utils.data.DataLoader(mnist_testset,  batch_size=batch_size_test, shuffle=True)


    loss_fn = nn.BCELoss()  # Use the binary_crossentropy loss for black/white pixeel
    #loss_fn = nn.MSELoss()
    learning_rate = 0.001
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)



    # Only do plotting if you have IPython, Jupyter, or using Colab
    list_running_loss=[]
    for epoch in range(num_epochs):

        #-----
        model.eval()
        """ with torch.no_grad():
            #output = model(example_data.to(device) )
            rand_example = x_input[np.random.randint(0, len(x_input), 16)][1] # .reshape((4, 4, 1, 28, 28))
            rand_pred    = model(rand_example.to(device)).reshape(4,4,28,28) """

        #-----
        model.train(True)
        running_loss = 0.
        running_count = 0

        for x in train_loader:
            em    = x[1].to(device) 
            em_out = model(em)
            loss = loss_fn(em_out, x[0].to(device)) 

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_count += 1

        list_running_loss +=  [running_loss/running_count]

        for ep, loss_print in enumerate(list_running_loss):
            print('ep {}, loss={:.4f} '.format(ep, loss_print) )

    return model