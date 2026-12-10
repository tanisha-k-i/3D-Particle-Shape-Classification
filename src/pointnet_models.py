"""PointNet with input/feature transforms and PointNet++ single-scale grouping."""
import torch
from torch import nn

def conv_mlp(widths):
    layers=[]
    for a,b in zip(widths,widths[1:]): layers.extend([nn.Conv1d(a,b,1),nn.BatchNorm1d(b),nn.ReLU()])
    return nn.Sequential(*layers)

class Transform(nn.Module):
    def __init__(self,k):
        super().__init__();self.k=k;self.features=conv_mlp([k,64,128,1024])
        self.head=nn.Sequential(nn.Linear(1024,512),nn.ReLU(),nn.Linear(512,256),nn.ReLU(),nn.Linear(256,k*k))
        nn.init.zeros_(self.head[-1].weight);nn.init.zeros_(self.head[-1].bias)
    def forward(self,x):
        return self.head(self.features(x).amax(-1)).reshape(-1,self.k,self.k)+torch.eye(self.k,device=x.device)[None]

class PointNet(nn.Module):
    def __init__(self):
        super().__init__();self.input_transform=Transform(3);self.first=conv_mlp([3,64,64]);self.feature_transform=Transform(64)
        self.last=conv_mlp([64,64,128,1024]);self.head=nn.Sequential(nn.Linear(1024,512),nn.ReLU(),nn.Dropout(.3),nn.Linear(512,256),nn.ReLU(),nn.Dropout(.3),nn.Linear(256,4))
    def forward(self,points):
        x=points.transpose(1,2);x=torch.bmm(self.input_transform(x),x);x=self.first(x)
        transform=self.feature_transform(x);x=torch.bmm(transform,x);embedding=self.last(x).amax(-1)
        regularizer=((transform@transform.transpose(1,2)-torch.eye(64,device=x.device))**2).mean()
        return self.head(embedding),embedding,regularizer

def gather(points,indices):
    batches=torch.arange(points.shape[0],device=points.device).view(-1,*([1]*(indices.ndim-1)))
    return points[batches,indices]

def farthest_points(x,n):
    # Deterministic farthest-point sampling, starting farthest from the centroid.
    with torch.no_grad():
        selected=torch.zeros(x.shape[0],n,dtype=torch.long,device=x.device)
        distance=torch.full(x.shape[:2],float('inf'),device=x.device)
        farthest=((x-x.mean(1,keepdim=True))**2).sum(-1).argmax(-1)
        for i in range(n):
            selected[:,i]=farthest
            centroid=gather(x,farthest[:,None])
            distance=torch.minimum(distance,((x-centroid)**2).sum(-1))
            farthest=distance.argmax(-1)
        return selected

class SetAbstraction(nn.Module):
    def __init__(self,n,radius,k,widths):
        super().__init__();self.n=n;self.radius=radius;self.k=k
        layers=[]
        for a,b in zip(widths,widths[1:]):layers.extend([nn.Conv2d(a,b,1),nn.BatchNorm2d(b),nn.ReLU()])
        self.mlp=nn.Sequential(*layers)
    def forward(self,xyz,features=None):
        centres=gather(xyz,farthest_points(xyz,min(self.n,xyz.shape[1])))
        distances=torch.cdist(centres,xyz)
        values,indices=distances.topk(min(self.k,xyz.shape[1]),largest=False)
        indices=torch.where(values<=self.radius,indices,indices[:,:,:1].expand_as(indices))
        grouped=gather(xyz,indices)-centres[:,:,None,:]
        if features is not None:grouped=torch.cat([grouped,gather(features,indices)],-1)
        return centres,self.mlp(grouped.permute(0,3,1,2)).amax(-1).transpose(1,2)

class PointNetPP(nn.Module):
    def __init__(self):
        super().__init__();self.sa1=SetAbstraction(256,.2,32,[3,64,64,128]);self.sa2=SetAbstraction(64,.4,64,[131,128,128,256])
        self.global_mlp=conv_mlp([259,256,512,1024]);self.head=nn.Sequential(nn.Linear(1024,512),nn.ReLU(),nn.Dropout(.4),nn.Linear(512,256),nn.ReLU(),nn.Dropout(.4),nn.Linear(256,4))
    def forward(self,points):
        xyz,features=self.sa1(points);xyz,features=self.sa2(xyz,features)
        embedding=self.global_mlp(torch.cat([xyz,features],-1).transpose(1,2)).amax(-1)
        return self.head(embedding),embedding,embedding.new_zeros(())

def build_model(name):return {'pointnet':PointNet,'pointnetpp':PointNetPP}[name]()
