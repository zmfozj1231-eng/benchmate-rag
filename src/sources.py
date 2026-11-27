"""말뭉치로 쓰는 공개 장비 문서 목록. 저작권 때문에 PDF는 저장소에 넣지 않고 download.py 로 받는다."""

SOURCES = {
    # doc_id: (분류, 제목, URL)
    "hamamatsu_lcos_appnote": ("SLM", "Hamamatsu LCOS-SLM Application Note",
        "https://www.hamamatsu.com/content/dam/hamamatsu-photonics/sites/documents/99_SALES_LIBRARY/lpd/application_note_LCOS_E.pdf"),
    "hamamatsu_x15213_datasheet": ("SLM", "Hamamatsu LCOS-SLM X15213 series datasheet",
        "https://www.hamamatsu.com/content/dam/hamamatsu-photonics/sites/documents/99_SALES_LIBRARY/lpd/x15213_E.pdf"),
    "hamamatsu_lcos_technote": ("SLM", "Hamamatsu LCOS-SLM Technical Note",
        "https://gw-elog.mtk.nao.ac.jp/osl/uploads/3908_20250212105335_lcosslmtechnicalnotee.pdf"),
    "meadowlark_19x12_datasheet": ("SLM", "Meadowlark Optics 1920x1200 SLM datasheet",
        "https://photonics.laser2000.co.uk/wp-content/uploads/2024/07/SLM-19x12-Data-Sheet-1223.pdf"),
    "meadowlark_1024_datasheet": ("SLM", "Meadowlark Optics HSP/UHSP 1024x1024 SLM datasheet",
        "https://photonics.laser2000.co.uk/wp-content/uploads/2022/10/SLM-HSP-UHSP-1024-x-1024-Data-Sheet-Rev.0822.pdf"),
    "holoeye_catalog_v13": ("SLM", "HOLOEYE Spatial Light Modulators catalog v13",
        "https://exhibitors.world-of-photonics.com/download/1121_11_2_1648_2_1_176/laser-world-of-photonics_spatial_light_modulators_v13pdf.pdf"),
    "luminex_slm": ("SLM", "HOLOEYE Spatial Light Modulators overview (Luminex)",
        "https://www.optronics.co.jp/ad/luminex/img/Spatial_Light_Modulators.pdf"),
    "hene_kit_manual": ("Laser", "HeNe Laser Kit Manual v1.4 (U of Toronto)",
        "https://www.physics.utoronto.ca/~phy326/hene/Manual_HeNe_Kit_v1.4.pdf"),
    "flir_bfs_install": ("Camera", "FLIR Blackfly S Installation Guide",
        "https://edmundoptics.eu/document/download/540260"),
}
