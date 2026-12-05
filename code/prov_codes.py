# GSO administrative province codes (pre-2025) -> name; id = order in GSO yearbook / W_queen
CODES = {1:'Ha Noi',2:'Ha Giang',4:'Cao Bang',6:'Bac Kan',8:'Tuyen Quang',10:'Lao Cai',11:'Dien Bien',12:'Lai Chau',
14:'Son La',15:'Yen Bai',17:'Hoa Binh',19:'Thai Nguyen',20:'Lang Son',22:'Quang Ninh',24:'Bac Giang',25:'Phu Tho',
26:'Vinh Phuc',27:'Bac Ninh',30:'Hai Duong',31:'Hai Phong',33:'Hung Yen',34:'Thai Binh',35:'Ha Nam',36:'Nam Dinh',
37:'Ninh Binh',38:'Thanh Hoa',40:'Nghe An',42:'Ha Tinh',44:'Quang Binh',45:'Quang Tri',46:'Thua Thien-Hue',48:'Da Nang',
49:'Quang Nam',51:'Quang Ngai',52:'Binh Dinh',54:'Phu Yen',56:'Khanh Hoa',58:'Ninh Thuan',60:'Binh Thuan',62:'Kon Tum',
64:'Gia Lai',66:'Dak Lak',67:'Dak Nong',68:'Lam Dong',70:'Binh Phuoc',72:'Tay Ninh',74:'Binh Duong',75:'Dong Nai',
77:'Ba Ria - Vung Tau',79:'Ho Chi Minh city',80:'Long An',82:'Tien Giang',83:'Ben Tre',84:'Tra Vinh',86:'Vinh Long',
87:'Dong Thap',89:'An Giang',91:'Kien Giang',92:'Can Tho',93:'Hau Giang',94:'Soc Trang',95:'Bac Lieu',96:'Ca Mau'}
# yearbook order (id 1..63), as in the GSO provincial yearbooks
ORDER = ['Ha Noi','Vinh Phuc','Bac Ninh','Quang Ninh','Hai Duong','Hai Phong','Hung Yen','Thai Binh','Ha Nam','Nam Dinh',
'Ninh Binh','Ha Giang','Cao Bang','Bac Kan','Tuyen Quang','Lao Cai','Yen Bai','Thai Nguyen','Lang Son','Bac Giang',
'Phu Tho','Dien Bien','Lai Chau','Son La','Hoa Binh','Thanh Hoa','Nghe An','Ha Tinh','Quang Binh','Quang Tri',
'Thua Thien-Hue','Da Nang','Quang Nam','Quang Ngai','Binh Dinh','Phu Yen','Khanh Hoa','Ninh Thuan','Binh Thuan','Kon Tum',
'Gia Lai','Dak Lak','Dak Nong','Lam Dong','Binh Phuoc','Tay Ninh','Binh Duong','Dong Nai','Ba Ria - Vung Tau','Ho Chi Minh city',
'Long An','Tien Giang','Ben Tre','Tra Vinh','Vinh Long','Dong Thap','An Giang','Kien Giang','Can Tho','Hau Giang',
'Soc Trang','Bac Lieu','Ca Mau']
ID = {n:i+1 for i,n in enumerate(ORDER)}
CODE2ID = {c:ID[n] for c,n in CODES.items()}
# 2025 merger (Resolution 202/2025/QH15): new province -> old provinces
MERGE = {'Tuyen Quang':['Tuyen Quang','Ha Giang'],'Lao Cai':['Lao Cai','Yen Bai'],'Thai Nguyen':['Thai Nguyen','Bac Kan'],
'Phu Tho':['Phu Tho','Vinh Phuc','Hoa Binh'],'Bac Ninh':['Bac Ninh','Bac Giang'],'Hung Yen':['Hung Yen','Thai Binh'],
'Hai Phong':['Hai Phong','Hai Duong'],'Ninh Binh':['Ninh Binh','Ha Nam','Nam Dinh'],'Quang Tri':['Quang Tri','Quang Binh'],
'Da Nang':['Da Nang','Quang Nam'],'Quang Ngai':['Quang Ngai','Kon Tum'],'Gia Lai':['Gia Lai','Binh Dinh'],
'Khanh Hoa':['Khanh Hoa','Ninh Thuan'],'Lam Dong':['Lam Dong','Dak Nong','Binh Thuan'],'Dak Lak':['Dak Lak','Phu Yen'],
'Ho Chi Minh city':['Ho Chi Minh city','Binh Duong','Ba Ria - Vung Tau'],'Dong Nai':['Dong Nai','Binh Phuoc'],
'Tay Ninh':['Tay Ninh','Long An'],'Can Tho':['Can Tho','Soc Trang','Hau Giang'],'Vinh Long':['Vinh Long','Ben Tre','Tra Vinh'],
'Dong Thap':['Dong Thap','Tien Giang'],'Ca Mau':['Ca Mau','Bac Lieu'],'An Giang':['An Giang','Kien Giang']}
OLD2NEW = {o:k for k,v in MERGE.items() for o in v}
for n in ORDER: OLD2NEW.setdefault(n,n)
assert len(CODES)==63 and len(set(OLD2NEW.values()))==34
