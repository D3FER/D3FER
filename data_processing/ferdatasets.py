import torch.utils.data as data
import os
import cv2
import pandas as pd


def load_img(img_dir, img_list_file, phase):
    paths = []
    labels = []

    img_list_file = os.path.join(img_dir, img_list_file)
    with open(img_list_file, 'r') as imf:
        for line in imf:
            line = line.strip().split(' ')[0].split('/')
            imn = line[-1]
            labels.append(float(line[0]))
            paths.append(os.path.join(img_dir, phase, imn) + '.png')

    return paths, labels

class RafDataSet(data.Dataset):
    def __init__(self, raf_path, phase,noise, transform=None):
        self.phase = phase
        self.transform = transform
        self.raf_path = raf_path

        NAME_COLUMN = 0
        LABEL_COLUMN = 1
        if noise==0:
            train_label_path="/home/Data/RAF/basic/EmoLabel/list_patition_label.txt"
        else:
              train_label_path = f'/home/MCNL/noise_label/RAF_Label/{noise}noise_train.txt'
        if phase == 'train':
            df = pd.read_csv(train_label_path, sep=' ', header=None)
            dataset = df[df[NAME_COLUMN].str.startswith('train')]
        else:
            df = pd.read_csv(os.path.join(self.raf_path, 'EmoLabel/list_patition_label.txt'), sep=' ', header=None)
            dataset = df[df[NAME_COLUMN].str.startswith('test')]
        # df= pd.read_csv(os.path.join(self.raf_path, 'EmoLabel/list_patition_label.txt'), sep=' ', header=None)
        # if self.phase=='train':
        #     dataset = df[df[NAME_COLUMN].str.startswith('train')]
        # else:
        #     dataset = df[df[NAME_COLUMN].str.startswith('test')]
        self.label = dataset.iloc[:, LABEL_COLUMN].values - 1  # 0:Surprise, 1:Fear, 2:Disgust, 3:Happiness, 4:Sadness, 5:Anger, 6:Neutral
        file_names = dataset.iloc[:, NAME_COLUMN].values

        self.new_label = []
        class_dict = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0}
        for label in self.label:
            self.new_label.append(self.change_emotion_label_same_as_affectnet(label))
            class_dict[self.change_emotion_label_same_as_affectnet(label)] += 1

        self.label = self.new_label
        # print(class_dict)

        self.file_paths = []
        # use raf aligned images for training/testing
        for f in file_names:
            f = f.split(".")[0]
            f = f + "_aligned.jpg"
            path = os.path.join(self.raf_path, 'Image/aligned', f)
            self.file_paths.append(path)

    def change_emotion_label_same_as_affectnet(self, emo_to_return):
        """
        Parse labels to make them compatible with AffectNet.
        #https://github.com/siqueira-hc/Efficient-Facial-Feature-Learning-with-Wide-Ensemble-based-Convolutional-Neural-Networks/blob/master/model/utils/udata.py
        """

        if emo_to_return == 0:
            emo_to_return = 3
        elif emo_to_return == 1:
            emo_to_return = 4
        elif emo_to_return == 2:
            emo_to_return = 5
        elif emo_to_return == 3:
            emo_to_return = 1
        elif emo_to_return == 4:
            emo_to_return = 2
        elif emo_to_return == 5:
            emo_to_return = 6
        elif emo_to_return == 6:
            emo_to_return = 0

        return emo_to_return

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        org_image = cv2.imread(path)
        image = org_image[:, :, ::-1]  # BGR to RGB
        label = self.label[idx]

        if self.transform[0] is not None:
            image1 = self.transform[0](image)
            image2 = self.transform[1](image)

        return image1, image2, label, idx


class FER_Plus_DataSet(data.Dataset):
    def __init__(self, fer_path, phase, noise,transform=None, basic_aug=False):
        self.phase = phase
        self.transform = transform
        # self.ferplus_path = args.ferplus_path
        # print(args.ferplus_path)

        if self.phase == 'FER2013Train':
            img_list_file = f'/home/MCNL/noise_label/FERPlus_label/inject{noise}noise.txt'
            #img_list_file = 'FERplus_dir/dlib_ferplus_train_center_crop_range_list.txt'
        else:

            img_list_file = 'FERplus_dir/dlib_ferplus_val_center_crop_range_list.txt'
            # img_list_file = '/opt/data/private/databases/chanllege/FERplus_dir/jianfei_occlusion_list.txt'
            # img_list_file = '/opt/data/private/databases/chanllege/FERplus_dir/pose_30_ferplus_list.txt'
        self.file_paths, self.label = load_img(fer_path, img_list_file, self.phase)
        # self.basic_aug = basic_aug
        # self.aug_func = [filp_image, add_g]
        # change label as AffectNet
        self.new_label = []
        class_dict = {0: 0, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0, 6: 0,7:0}
        for label in self.label:
            self.new_label.append(self.change_emotion_label_same_as_affectnet(label))
            class_dict[self.change_emotion_label_same_as_affectnet(label)] += 1

        self.label = self.new_label
    def change_emotion_label_same_as_affectnet(self, emo_to_return):
        """
        Parse labels to make them compatible with AffectNet.
        #https://github.com/siqueira-hc/Efficient-Facial-Feature-Learning-with-Wide-Ensemble-based-Convolutional-Neural-Networks/blob/master/model/utils/udata.py
        """
        if emo_to_return == 0:
            emo_to_return = 0
        elif emo_to_return == 1:
            emo_to_return = 1
        elif emo_to_return == 2:
            emo_to_return = 3
        elif emo_to_return == 3:
            emo_to_return = 2
        elif emo_to_return == 4:
            emo_to_return = 6
        elif emo_to_return == 5:
            emo_to_return = 5
        elif emo_to_return == 6:
            emo_to_return = 4
        elif emo_to_return == 7:
            emo_to_return = 7
        return emo_to_return

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        # print(path)
        image = cv2.imread(path)
        image = image[:, :, ::-1]  # BGR to RGB
        label = int(self.label[idx])
        # if self.phase == 'FER2013Train':
        #     if self.basic_aug and random.uniform(0, 1) > 0.5:
        #         index = random.randint(0, 1)
        #         image = self.aug_func[index](image)

        if self.transform[0] is not None:
            image1 = self.transform[0](image)
            image2 = self.transform[1](image)

        return image1, image2, label, idx


class Affectdataset(data.Dataset):
    def __init__(self, root, num_class=7,noise=0,train=False,basic_aug = False, transform=None):
        self.root = root
        self.train = train
        self.transform = transform
        # print(num_class)

        NAME_COLUMN = 0
        LABEL_COLUMN = 1
        if num_class == 7:
            df_train = pd.read_csv(
                os.path.join(self.root, 'AffectNet_dir/train_affectnet7part_list.txt'), sep=' ',
                header=None)
            df_train_noise=pd.read_csv(f"/home/MCNL/noise_label/AffectNet-7/train_affect{noise}noise.txt",sep=' ',header=None)
            df_train.iloc[:,1]=df_train_noise.iloc[:,0]
            df_valid = pd.read_csv(
                os.path.join(self.root, "AffectNet_dir/val_affectnet7part_list.txt"), sep=' ',
                header=None)

        elif num_class == 8:
            df_train = pd.read_csv(
                os.path.join(self.root, 'AffectNet_dir/train_affectnet8part_list.txt'), sep=' ',
                header=None)
            df_valid = pd.read_csv(
                os.path.join(self.root, "AffectNet_dir/val_affectnet8part_list.txt"), sep=' ',
                header=None)
        if self.train:
            dataset = df_train
        else:
            dataset = df_valid

        file_names = dataset.iloc[:, NAME_COLUMN].values
        self.targets = dataset.iloc[:, LABEL_COLUMN].values


        # xx=dataset.iloc[:, LABEL_COLUMN].values
        # yy=df_train_noise.iloc[:,0].values
        # c=0
        # for i in range(len(yy)):
        #     if xx[i]!=yy[i]:
        #         c+=1
        # print(c/len(yy))

        # 0:Surprise, 1:Fear, 2:Disgust, 3:Happiness, 4:Sadness, 5:Anger, 6:Neutral

        self.file_paths = []

        for f in file_names:
            # f = f.split(".")[0]
            # f = f + "_aligned.jpg"
            if self.train:
                path = os.path.join(self.root, 'train', f)
            else:
                path = os.path.join(self.root, 'test', f)
            # print(path)
            # sys.exit()
            self.file_paths.append(path)

        # self.basic_aug = basic_aug
        # self.aug_func = [flip_image, add_g]
        #######################################################################################

    def __len__(self):
        return len(self.file_paths)

    def get_labels(self):
        return self.targets

    def __getitem__(self, idx):
        path = self.file_paths[idx]
        image = cv2.imread(path)
        # print('++++++++++++++++++++')
        # print(path)
        # print(image.shape)
        image = image[:, :, ::-1]  # BGR to RGB
        target = self.targets[idx]
        # if self.train:
        #     if self.basic_aug and random.uniform(0, 1) > 0.5:
        #         index = random.randint(0, 1)
        #         image = self.aug_func[index](image)

        if self.transform[0] is not None:
            image1 = self.transform[0](image)
            image2 = self.transform[1](image)
        return image1,image2, target,idx