package com.example.parcels;

import static org.assertj.core.api.Assertions.assertThat;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.get;
import static org.springframework.test.web.servlet.request.MockMvcRequestBuilders.post;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.jsonPath;
import static org.springframework.test.web.servlet.result.MockMvcResultMatchers.status;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.autoconfigure.web.servlet.AutoConfigureMockMvc;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.cache.CacheManager;
import org.springframework.test.web.servlet.MockMvc;

@SpringBootTest
@AutoConfigureMockMvc
class CarrierControllerTest {

    @Autowired
    private MockMvc mockMvc;

    @Autowired
    private CacheManager cacheManager;

    @Test
    void findsARegisteredCarrierAndCachesItsName() throws Exception {
        mockMvc.perform(post("/api/carriers/fast").param("name", "Fast Parcel"))
                .andExpect(status().isCreated());

        mockMvc.perform(get("/api/carriers/fast"))
                .andExpect(status().isOk())
                .andExpect(jsonPath("$.name").value("Fast Parcel"));

        assertThat(cacheManager.getCache("carriers").get("fast", String.class)).isEqualTo("Fast Parcel");
    }

    @Test
    void hidesAnInactiveCarrier() throws Exception {
        mockMvc.perform(get("/api/carriers/old-post"))
                .andExpect(status().isNotFound())
                .andExpect(jsonPath("$.detail").value("Unknown carrier: old-post"));
    }
}
