import torch
import torch.nn as nn
import torchvision.models as models
from transformers import BertModel, BertTokenizer

class M4CXR(nn.Module):
    def __init__(self):
        super(M4CXR, self).__init__()
        self.vision_encoder = models.resnet50(pretrained=True)
        self.vision_encoder = nn.Sequential(*list(self.vision_encoder.children())[:-1])

        self.text_encoder = BertModel.from_pretrained('bert-base-uncased')
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        self.vision_projection = nn.Linear(2048, 768)
        self.report_head = nn.Linear(768, 30522) 
        self.vqa_head = nn.Linear(768, 30522)
        self.grounding_head = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, 4),
            nn.Sigmoid()
        )
        
    def forward(self, image, text, task):
        vision_features = self.vision_encoder(image)
        vision_features = vision_features.squeeze(-1).squeeze(-1)
        vision_features = self.vision_projection(vision_features)
        text_outputs = self.text_encoder(**text)
        text_features = text_outputs.last_hidden_state.mean(dim=1)
        combined = vision_features + text_features
        if task == 'report':
            return self.report_head(combined)
        elif task == 'vqa':
            return self.vqa_head(combined)
        elif task == 'grounding':
            return self.grounding_head(combined)