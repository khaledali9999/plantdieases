import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

# 1. إعدادات واجهة الموقع
st.set_page_config(page_title="Plant Disease Detection", page_icon="🌿")
st.title("🌿 نظام تشخيص أمراض النبات")
st.write("ارفع صورة لورقة نبات وسيقوم الموديل بتحليلها فوراً")

# 2. تحميل الموديل (تأكد أن ملف my_plant_model.h5 في نفس الفولدر)
@st.cache_resource
def load_model():
    return tf.keras.models.load_model('my_plant_model.h5')

model = load_model()

# 3. قائمة أسماء الأمراض (نفس الترتيب اللي الموديل اتدرب عليه)
class_names = [
    'Pepper__bell___Bacterial_spot', 'Pepper__bell___healthy', 'Potato___Early_blight', 
    'Potato___Late_blight', 'Potato___healthy', 'Tomato_Bacterial_spot', 
    'Tomato_Early_blight', 'Tomato_Late_blight', 'Tomato_Leaf_Mold', 
    'Tomato_Septoria_leaf_spot', 'Tomato_Spider_mites_Two_spotted_spider_mite', 
    'Tomato__Target_Spot', 'Tomato__Tomato_YellowLeaf__Curl_Virus', 
    'Tomato__Tomato_mosaic_virus', 'Tomato_healthy'
]

# 4. خانة رفع الصورة
file = st.file_uploader("برجاء اختيار صورة...", type=["jpg", "png", "jpeg"])

if file:
    # أ. عرض الصورة للمستخدم
    img = Image.open(file)
    st.image(img, caption="الصورة المرفوعة", use_container_width=True)
    
    # ب. معالجة الصورة (الحل السحري للـ ValueError)
    # تحويل لـ RGB لضمان وجود 3 قنوات ألوان فقط ومسح الشفافية
    img = img.convert("RGB") 
    
    # تغيير الحجم للمقاس المطلوب 128x128
    img = img.resize((128, 128))
    
    # تحويل الصورة لمصفوفة أرقام
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    
    # إضافة بُعد إضافي (Batch Dimension) ليصبح الشكل (1, 128, 128, 3)
    img_array = tf.expand_dims(img_array, 0) 
    
    # ج. التوقع (Prediction)
    st.write("جاري التحليل... انتظر لحظة")
    prediction = model.predict(img_array)
    index = np.argmax(prediction[0])
    confidence = np.max(prediction[0]) * 100
    
    # د. عرض النتيجة النهائية بشكل شيك
    st.divider()
    st.success(f"التشخيص المتوقع: **{class_names[index]}**")
    st.info(f"نسبة التأكد: **{confidence:.2f}%**")
    
    # هـ. نصيحة إضافية
    if confidence < 70:
        st.warning("⚠️ نسبة التأكد منخفضة، يرجى محاولة رفع صورة أوضح وفي إضاءة أفضل.")